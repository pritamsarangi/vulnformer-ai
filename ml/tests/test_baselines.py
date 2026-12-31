from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from vulnformer.data import clean, splits
from vulnformer.data.common import COMMON_SCHEMA
from vulnformer.eval import bootstrap, metrics
from vulnformer.models import baselines, protocol, regex_baseline


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    payload = [
        {
            "id": str(row["id"]),
            "source_dataset": str(row["source_dataset"]),
            "source_split": str(row["source_split"]),
            "project": str(row["project"]),
            "commit": str(row["commit"]),
            "language": "c",
            "function_code": str(row["function_code"]),
            "label": int(row["label"]),
            "cve_id": None,
            "date": None,
            "cwe_ids": None,
        }
        for row in rows
    ]
    pq.write_table(pa.Table.from_pylist(payload, schema=COMMON_SCHEMA), path)


def _setup_synthetic_baselines_workspace(root: Path, *, max_iter: int = 200) -> Path:
    proc = root / "ml" / "data" / "processed"
    proc.mkdir(parents=True)
    (proc / "ingestion_manifest.json").write_text(
        json.dumps(
            {
                "datasets": {
                    "devign": {"revision_sha": "sha_d"},
                    "bigvul": {"revision_sha": "sha_b"},
                    "primevul": {"revision_sha": "sha_p"},
                }
            }
        ),
        encoding="utf-8",
    )

    dev_rows = [
        {"id": f"dev:ff:{i}:v", "source_dataset": "devign", "source_split": "train", "project": "FFmpeg",
         "commit": f"{i:040x}", "function_code": f"void ff_v{i}(char *a) {{ strcpy(a, \"x\"); }}", "label": 1}
        for i in range(1, 5)
    ] + [
        {"id": f"dev:ff:{i}:s", "source_dataset": "devign", "source_split": "train", "project": "FFmpeg",
         "commit": f"{i:040x}", "function_code": f"void ff_s{i}() {{ int x = {i}; }}", "label": 0}
        for i in range(1, 5)
    ] + [
        {"id": f"dev:qm:{i}:v", "source_dataset": "devign", "source_split": "test", "project": "qemu",
         "commit": f"{100 + i:040x}", "function_code": f"void qm_v{i}(char *a) {{ gets(a); }}", "label": 1}
        for i in range(1, 5)
    ] + [
        {"id": f"dev:qm:{i}:s", "source_dataset": "devign", "source_split": "test", "project": "qemu",
         "commit": f"{100 + i:040x}", "function_code": f"void qm_s{i}() {{ int y = {i}; }}", "label": 0}
        for i in range(1, 5)
    ] + [
        # Conflict pair in devign -> excluded from devign_scoring (16 scoring rows vs 18 purge rows)
        {"id": "dev:ff:c0", "source_dataset": "devign", "source_split": "validation", "project": "FFmpeg",
         "commit": "c" * 40, "function_code": "void ff_conflict() {}", "label": 0},
        {"id": "dev:ff:c1", "source_dataset": "devign", "source_split": "validation", "project": "FFmpeg",
         "commit": "c" * 40, "function_code": "void ff_conflict() {}", "label": 1},
    ]
    _write_rows(proc / "devign.parquet", dev_rows)

    _write_rows(
        proc / "bigvul.parquet",
        [
            {"id": "bv:tr:1", "source_dataset": "bigvul", "source_split": "train", "project": "curl",
             "commit": "b" * 40, "function_code": "void bv_vuln_1(char *p) { strcpy(p, \"hi\"); return; }", "label": 1},
            {"id": "bv:tr:2", "source_dataset": "bigvul", "source_split": "train", "project": "curl",
             "commit": "d" * 40, "function_code": "int bv_safe_2() { int ok = 1; return ok; }", "label": 0},
            {"id": "bv:tr:ff", "source_dataset": "bigvul", "source_split": "train", "project": "FFmpeg",
             "commit": "e" * 40, "function_code": "int bv_ff_safe() { int z = 9; return z; }", "label": 0},
        ],
    )

    pv_rows = [
        {"id": "pv:tr:1", "source_dataset": "primevul", "source_split": "train", "project": "linux",
         "commit": "1" * 40, "function_code": "void bad_cpy(char *d, char *s) { strcpy(d, s); }", "label": 1},
        {"id": "pv:tr:2", "source_dataset": "primevul", "source_split": "train", "project": "openssl",
         "commit": "2" * 40, "function_code": "void bad_mem(char *d, char *s) { memcpy(d, s, 64); }", "label": 1},
        {"id": "pv:tr:3", "source_dataset": "primevul", "source_split": "train", "project": "linux",
         "commit": "1" * 40, "function_code": "int safe_add(int a, int b) { return a + b; }", "label": 0},
        {"id": "pv:tr:4", "source_dataset": "primevul", "source_split": "train", "project": "FFmpeg",
         "commit": "4" * 40, "function_code": "int safe_ff(int k) { return k * 2; }", "label": 0},
        {"id": "pv:val:1", "source_dataset": "primevul", "source_split": "validation", "project": "linux",
         "commit": "5" * 40, "function_code": "void v_bad(char *b) { strcpy(b, \"a\"); }", "label": 1},
        {"id": "pv:val:2", "source_dataset": "primevul", "source_split": "validation", "project": "tar",
         "commit": "6" * 40, "function_code": "void v_bad2(char *b) { memcpy(b, \"b\", 4); }", "label": 1},
        {"id": "pv:val:3", "source_dataset": "primevul", "source_split": "validation", "project": "tar",
         "commit": "7" * 40, "function_code": "int v_ok(int x) { return x + 1; }", "label": 0},
        {"id": "pv:val:4", "source_dataset": "primevul", "source_split": "validation", "project": "curl",
         "commit": "8" * 40, "function_code": "int v_ok2(int y) { return y - 1; }", "label": 0},
        {"id": "pv:test:1", "source_dataset": "primevul", "source_split": "test", "project": "linux",
         "commit": "9" * 40, "function_code": "void t_bad(char *b) { strcpy(b, \"z\"); }", "label": 1},
        {"id": "pv:test:2", "source_dataset": "primevul", "source_split": "test", "project": "tar",
         "commit": "a" * 40, "function_code": "int t_ok(int n) { return n; }", "label": 0},
    ]
    _write_rows(proc / "primevul.parquet", pv_rows)

    clean.run_cleaning(root)
    splits.main(["--seed", "42", "--dev-small-fraction", "0.5", "--devign-val-fraction", "0.25"], repo_root=root)

    cfg_path = root / "ml" / "configs" / "phase1_baselines.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "seed": 42,
        "batch_size": 1000,
        "bootstrap_iterations": 25,
        "dev_output_path": "results/phase1_baselines_dev.json",
        "val_output_path": "results/phase1_baselines_val.json",
        "test_output_path": "results/phase1_baselines_test.json",
        "regex_rule_sets": {
            "classic": {"gets": r"\bgets\s*\(", "strcpy": r"\bstrcpy\s*\("},
            "broad": {"gets": r"\bgets\s*\(", "strcpy": r"\bstrcpy\s*\(", "memcpy": r"\bmemcpy\s*\("},
        },
        "tfidf_grid": {
            "vectorizers": [
                {"name": "uni", "ngram_range": [1, 1], "min_df": 1, "max_features": 200, "sublinear_tf": True}
            ],
            "classifiers": [
                {"C": 1.0, "class_weight": None},
                {"C": 1.0, "class_weight": "balanced"},
            ],
            "max_iter": max_iter,
        },
    }
    cfg_path.write_bytes(yaml.safe_dump(cfg, sort_keys=False).encode("utf-8"))
    return cfg_path


def _clean_env_snapshot(_repo_root: Path) -> dict[str, object]:
    return {"git_commit": "0" * 40, "git_dirty": False}


class BaselinesTests(unittest.TestCase):
    def test_baselines_cli_module_does_not_reexport_split_helpers(self) -> None:
        self.assertFalse(hasattr(baselines, "RegexVulnerabilityBaseline"))
        self.assertFalse(hasattr(baselines, "bootstrap_commit_group_cis"))
        self.assertFalse(hasattr(baselines, "run_validation_stage"))
        self.assertFalse(hasattr(baselines, "run_test_stage"))

    def test_regex_rule_sets_classic_and_broad_strip_comments_and_use_operating_point(self) -> None:
        rule_sets = {
            "classic": {"strcpy": r"\bstrcpy\s*\(", "gets": r"\bgets\s*\("},
            "broad": {"strcpy": r"\bstrcpy\s*\(", "gets": r"\bgets\s*\(", "memcpy": r"\bmemcpy\s*\("},
        }
        codes = [
            "void a(char *d, char *s) { strcpy(d, s); }",        # hits both (TP)
            "void b(char *d, char *s) { memcpy(d, s, 4); }",     # hits broad only (TP)
            "// strcpy(d, s); safe comment\nint ok() { return 0; }",  # comment ignored (TN)
            "/* gets(buf); */ int ok2() { return 1; }",          # block comment ignored (TN)
            "void fp_fn(char *d) { gets(d); }",                  # hits both (FP)
        ]
        labels = [1, 1, 0, 0, 0]
        res = regex_baseline.evaluate_regex_rule_sets(rule_sets, codes, labels)

        self.assertEqual(set(res.keys()), {"classic", "broad"})
        for entry in res.values():
            self.assertEqual(entry["model_type"], "regex_single_operating_point")
            self.assertNotIn("top_fractions", entry)
            self.assertNotIn("average_precision", entry)

        self.assertEqual(res["classic"]["operating_point"]["confusion_matrix"], {"tn": 2, "fp": 1, "fn": 1, "tp": 1})
        self.assertEqual(res["broad"]["operating_point"]["confusion_matrix"], {"tn": 2, "fp": 1, "fn": 0, "tp": 2})

    def test_vectorized_bootstrap_matches_metrics_module_under_ties_and_is_seeded(self) -> None:
        y_true = [0, 1, 0, 1, 0, 1, 0, 0, 1, 0]
        y_score = [0.5, 0.9, 0.1, 0.5, 0.85, 0.7, 0.7, 0.2, 0.9, 0.5]
        groups = ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4", "g5", "g5"]

        ap, r1, r5 = bootstrap.fast_ap_and_recall_at_fpr(
            np.asarray(y_true, dtype=np.int64),
            np.asarray(y_score, dtype=np.float64),
            total_pos=sum(y_true),
            total_neg=len(y_true) - sum(y_true),
        )
        self.assertAlmostEqual(ap, metrics.average_precision(y_true, y_score), places=12)
        self.assertAlmostEqual(r1, metrics.recall_at_fpr(y_true, y_score, 0.01)["recall"], places=12)
        self.assertAlmostEqual(r5, metrics.recall_at_fpr(y_true, y_score, 0.05)["recall"], places=12)

        ci1 = bootstrap.bootstrap_commit_group_cis(y_true, y_score, groups, n_bootstrap=30, seed=7)
        ci2 = bootstrap.bootstrap_commit_group_cis(y_true, y_score, groups, n_bootstrap=30, seed=7)
        self.assertEqual(ci1, ci2)
        self.assertEqual(ci1["n_groups"], 5)

    def test_git_dirty_and_unknown_none_refuse_without_allow_dirty_and_capture_convergence(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _setup_synthetic_baselines_workspace(root, max_iter=1)

            # TemporaryDirectory has no .git -> git_dirty is None (unknown) -> must refuse without --allow-dirty
            with self.assertRaisesRegex(RuntimeError, r"git_dirty=None.*--allow-dirty"):
                baselines.main(["--config", str(cfg_path), "--stage", "val"], repo_root=root)

            # Explicit git_dirty=True also refuses without --allow-dirty, and succeeds with --allow-dirty
            with patch.object(
                protocol,
                "capture_env_snapshot",
                return_value={"git_commit": "0" * 40, "git_dirty": True},
            ):
                with self.assertRaisesRegex(RuntimeError, r"git_dirty=True.*--allow-dirty"):
                    baselines.main(["--config", str(cfg_path), "--stage", "val"], repo_root=root)

                rc = baselines.main(
                    ["--config", str(cfg_path), "--stage", "val", "--dev-run", "--allow-dirty"],
                    repo_root=root,
                )
            self.assertEqual(rc, 0)
            dev_data = json.loads((root / "results" / "phase1_baselines_dev.json").read_text(encoding="utf-8"))
            diag = dev_data["baselines"]["tfidf_logreg"]["track_d_dev_small"]["best_fit_diagnostics"]
            self.assertEqual(diag["max_iter"], 1)
            self.assertEqual(diag["n_iter"], [1])
            self.assertFalse(diag["converged"])
            self.assertTrue(diag["convergence_warnings"])

    def test_dev_run_and_validation_stage_isolation_and_secondary_single_class_error(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _setup_synthetic_baselines_workspace(root)

            with patch.object(protocol, "capture_env_snapshot", side_effect=_clean_env_snapshot):
                # --dev-run rejected in --stage test
                with self.assertRaisesRegex(ValueError, r"--dev-run is only supported with '--stage val'"):
                    baselines.main(["--config", str(cfg_path), "--stage", "test", "--dev-run"], repo_root=root)

                # --stage test must abort before --stage val freezes results
                with self.assertRaisesRegex(FileNotFoundError, r"Run '--stage val' before running '--stage test'"):
                    baselines.main(["--config", str(cfg_path), "--stage", "test"], repo_root=root)

                # Secondary single-class error check (Req 1): overwrite secondary val TSV with 1-class row
                sec_val_tsv = root / "ml" / "data" / "splits" / "secondary_devign_ffmpeg_val.tsv"
                orig_sec_bytes = sec_val_tsv.read_bytes()
                sec_lines = orig_sec_bytes.decode("utf-8").split("\n")
                sec_val_tsv.write_bytes((sec_lines[0] + "\n" + sec_lines[1] + "\n").encode("utf-8"))
                baselines.main(["--config", str(cfg_path), "--stage", "val"], repo_root=root)
                with self.assertRaisesRegex(ValueError, r"must contain both positive and negative classes"):
                    baselines.main(["--config", str(cfg_path), "--stage", "test"], repo_root=root)
                sec_val_tsv.write_bytes(orig_sec_bytes)

                # Remove test, devign, and processed parquets while spying -> --dev-run and --stage val both succeed
                (root / "ml" / "data" / "clean" / "primevul_test.parquet").unlink()
                (root / "ml" / "data" / "clean" / "devign_eval.parquet").unlink()
                for ds in ("devign", "bigvul", "primevul"):
                    (root / "ml" / "data" / "processed" / f"{ds}.parquet").unlink()

                opened: list[Path] = []
                real_pf = pq.ParquetFile

                def _spy_pf(path, *args, **kwargs):
                    opened.append(Path(path).resolve())
                    return real_pf(path, *args, **kwargs)

                with patch("vulnformer.models.protocol.pq.ParquetFile", side_effect=_spy_pf):
                    rc_dev = baselines.main(
                        ["--config", str(cfg_path), "--stage", "val", "--dev-run"], repo_root=root
                    )
                    rc_val = baselines.main(
                        ["--config", str(cfg_path), "--stage", "val"], repo_root=root
                    )
            self.assertEqual(rc_dev, 0)
            self.assertEqual(rc_val, 0)
            self.assertTrue(opened)
            for p in opened:
                rel = p.relative_to(root).as_posix().lower()
                self.assertNotIn("test", rel)
                self.assertNotIn("devign", rel)
                self.assertNotIn("processed", rel)

            dev_json = json.loads((root / "results" / "phase1_baselines_dev.json").read_text(encoding="utf-8"))
            self.assertTrue(dev_json["dev_run"])
            self.assertFalse(dev_json["partial_tracks_run"])
            self.assertEqual(dev_json["selected_tracks"], ["track_d_dev_small"])
            self.assertEqual(
                dev_json["mandatory_floor_baselines"],
                ["regex_rule.classic", "regex_rule.broad", "length_only"],
            )
            self.assertGreaterEqual(dev_json["elapsed_seconds"], 0.0)
            self.assertIn("track_d_dev_small", dev_json["baselines"]["tfidf_logreg"])
            self.assertIn("track_d_dev_small", dev_json["track_resources"])
            self.assertGreaterEqual(dev_json["track_resources"]["track_d_dev_small"]["elapsed_seconds"], 0.0)
            if dev_json.get("peak_rss_mb") is not None:
                self.assertGreater(dev_json["peak_rss_mb"], 0.0)
            len_d = dev_json["baselines"]["length_only"]["track_d_dev_small"]
            tf_d = dev_json["baselines"]["tfidf_logreg"]["track_d_dev_small"]
            self.assertGreaterEqual(len_d["elapsed_seconds"], 0.0)
            self.assertGreaterEqual(tf_d["elapsed_seconds"], 0.0)
            self.assertIn("peak_rss_mb", len_d["resource_usage"])
            self.assertIn("peak_rss_mb", tf_d["resource_usage"])
            for trial in tf_d["all_trials"]:
                self.assertGreaterEqual(trial["elapsed_seconds"], 0.0)

    def test_tracks_subset_output_override_and_partial_val_guards(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _setup_synthetic_baselines_workspace(root)

            with patch.object(protocol, "capture_env_snapshot", side_effect=_clean_env_snapshot):
                with self.assertRaisesRegex(ValueError, r"Unknown validation track"):
                    baselines.main(
                        ["--config", str(cfg_path), "--stage", "val", "--tracks", "nonexistent_track"],
                        repo_root=root,
                    )

                with self.assertRaisesRegex(ValueError, r"--tracks cannot be combined with --dev-run"):
                    baselines.main(
                        [
                            "--config",
                            str(cfg_path),
                            "--stage",
                            "val",
                            "--dev-run",
                            "--tracks",
                            "track_a_primevul",
                        ],
                        repo_root=root,
                    )

                with self.assertRaisesRegex(ValueError, r"--tracks is only supported with '--stage val'"):
                    baselines.main(
                        ["--config", str(cfg_path), "--stage", "test", "--tracks", "track_a_primevul"],
                        repo_root=root,
                    )

                with self.assertRaisesRegex(ValueError, r"--output is only supported with '--stage val'"):
                    baselines.main(
                        ["--config", str(cfg_path), "--stage", "test", "--output", "scratch/out.json"],
                        repo_root=root,
                    )

                # Track A does not need BigVul at all
                (root / "ml" / "data" / "clean" / "bigvul_clean.parquet").unlink()
                custom_out = root / "scratch" / "track_a_only.json"
                rc = baselines.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--stage",
                        "val",
                        "--tracks",
                        "track_a_primevul",
                        "--output",
                        str(custom_out),
                    ],
                    repo_root=root,
                )
                self.assertEqual(rc, 0)
                self.assertTrue(custom_out.is_file())
                self.assertFalse((root / "results" / "phase1_baselines_val.json").exists())

                probe = json.loads(custom_out.read_text(encoding="utf-8"))
                self.assertTrue(probe["partial_tracks_run"])
                self.assertTrue(probe["never_used_for_reported_results"])
                self.assertEqual(probe["selected_tracks"], ["track_a_primevul"])
                self.assertEqual(list(probe["baselines"]["length_only"].keys()), ["track_a_primevul"])
                self.assertEqual(list(probe["baselines"]["tfidf_logreg"].keys()), ["track_a_primevul"])
                self.assertEqual(list(probe["track_resources"].keys()), ["track_a_primevul"])
                self.assertGreaterEqual(probe["track_resources"]["track_a_primevul"]["elapsed_seconds"], 0.0)

                # Partial validation written to default val_output_path must still be refused by --stage test
                baselines.main(
                    ["--config", str(cfg_path), "--stage", "val", "--tracks", "track_a_primevul"],
                    repo_root=root,
                )
                with self.assertRaisesRegex(ValueError, r"partial '--tracks' validation file"):
                    baselines.main(["--config", str(cfg_path), "--stage", "test"], repo_root=root)

    def test_end_to_end_provenance_parity_force_track_c_and_devign_scoring(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _setup_synthetic_baselines_workspace(root)

            with patch.object(protocol, "capture_env_snapshot", side_effect=_clean_env_snapshot):
                self.assertEqual(baselines.main(["--config", str(cfg_path), "--stage", "val"], repo_root=root), 0)
                val_path = root / "results" / "phase1_baselines_val.json"
                val_orig_bytes = val_path.read_bytes()
                val_data = json.loads(val_orig_bytes.decode("utf-8"))

                # Provenance guard: config edit without re-running --stage val must abort --stage test
                cfg_orig = cfg_path.read_bytes()
                cfg_path.write_bytes(cfg_orig + b"# modified\n")
                with self.assertRaisesRegex(RuntimeError, r"provenance mismatch for 'config_sha256'"):
                    baselines.main(["--config", str(cfg_path), "--stage", "test"], repo_root=root)
                cfg_path.write_bytes(cfg_orig)

                # Provenance guard: splits_manifest.json and eval_manifest.json mismatches abort --stage test
                sm_path = root / "ml" / "data" / "splits" / "splits_manifest.json"
                sm_orig = sm_path.read_bytes()
                sm_path.write_bytes(sm_orig + b" ")
                with self.assertRaisesRegex(RuntimeError, r"provenance mismatch for 'splits_manifest_sha256'"):
                    baselines.main(["--config", str(cfg_path), "--stage", "test"], repo_root=root)
                sm_path.write_bytes(sm_orig)

                em_path = root / "ml" / "data" / "splits" / "eval_manifest.json"
                em_orig = em_path.read_bytes()
                em_path.write_bytes(em_orig + b" ")
                with self.assertRaisesRegex(RuntimeError, r"provenance mismatch for 'eval_manifest_sha256'"):
                    baselines.main(["--config", str(cfg_path), "--stage", "test"], repo_root=root)
                em_path.write_bytes(em_orig)

                # Validation AP parity guard (Req 3): tamper frozen val AP -> must fail > 1e-6 check
                tampered_val = json.loads(val_orig_bytes.decode("utf-8"))
                tampered_val["baselines"]["tfidf_logreg"]["track_a_primevul"]["validation_metrics"]["average_precision"] = 0.123456
                val_path.write_bytes((json.dumps(tampered_val, indent=2) + "\n").encode("utf-8"))
                with self.assertRaisesRegex(AssertionError, r"Validation average precision parity check failed"):
                    baselines.main(["--config", str(cfg_path), "--stage", "test"], repo_root=root)
                val_path.write_bytes(val_orig_bytes)

                # First real --stage test succeeds
                self.assertEqual(baselines.main(["--config", str(cfg_path), "--stage", "test"], repo_root=root), 0)
                # Second run without --force refuses to overwrite
                with self.assertRaisesRegex(FileExistsError, r"without --force"):
                    baselines.main(["--config", str(cfg_path), "--stage", "test"], repo_root=root)
                # With --force overwrites cleanly
                self.assertEqual(
                    baselines.main(["--config", str(cfg_path), "--stage", "test", "--force"], repo_root=root),
                    0,
                )

            test_data = json.loads((root / "results" / "phase1_baselines_test.json").read_text(encoding="utf-8"))
            self.assertEqual(test_data["provenance"], val_data["provenance"])
            self.assertEqual(
                test_data["mandatory_floor_baselines"],
                ["regex_rule.classic", "regex_rule.broad", "length_only"],
            )
            self.assertEqual(test_data["eval_sets_evaluated"]["devign_scoring"]["rows"], 16)
            self.assertEqual(test_data["eval_sets_evaluated"]["primevul_test"]["rows"], 2)

            # Track C uses its own validation-frozen config & thresholds (Req 4) and passes val parity check
            val_c_pv = val_data["baselines"]["tfidf_logreg"]["track_c_primevul_no_devign_projects"]
            test_c_pv = test_data["baselines"]["tfidf_logreg"]["strict_project_external_no_devign_projects"]["track_c_primevul_no_devign_projects"]
            self.assertEqual(test_c_pv["frozen_config"], val_c_pv["best_config"])
            self.assertEqual(test_c_pv["frozen_thresholds"], val_c_pv["frozen_thresholds"])
            self.assertTrue(test_c_pv["val_parity_recheck"]["passed"])
            self.assertIn("bootstrap_ci", test_c_pv["evals"]["devign_scoring"])
            self.assertIn("fit_diagnostics", test_c_pv)
            self.assertEqual(test_c_pv["train_rows"], 3)

            sec = test_data["secondary_devign_ablation"]
            self.assertTrue(sec["never_comparable_to_primary_benchmark"])
            self.assertIn("bootstrap_ci", sec["ffmpeg_to_qemu"]["test_metrics"])
