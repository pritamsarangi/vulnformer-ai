from __future__ import annotations

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from vulnformer.data import clean, splits
from vulnformer.data.common import COMMON_SCHEMA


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


def _setup_synthetic_workspace(root: Path) -> None:
    proc = root / "ml" / "data" / "processed"
    proc.mkdir(parents=True)
    (proc / "ingestion_manifest.json").write_text(
        json.dumps(
            {
                "datasets": {
                    "devign": {"revision_sha": "sha_devign_test"},
                    "bigvul": {"revision_sha": "sha_bigvul_test"},
                    "primevul": {"revision_sha": "sha_primevul_test"},
                }
            }
        ),
        encoding="utf-8",
    )

    c_pv_val = "1" * 40
    c_pv_test = "2" * 40
    c_dev_ff = "3" * 40
    c_dev_qm = "4" * 40
    c_train_1 = "5" * 40
    c_train_2 = "6" * 40
    c_bv_only = "7" * 40

    _write_rows(
        proc / "devign.parquet",
        [
            {
                "id": "dev:0",
                "source_dataset": "devign",
                "source_split": "train",
                "project": "FFmpeg",
                "commit": c_dev_ff,
                "function_code": "void ff_1() { return; }",
                "label": 1,
            },
            # Same-label duplicate written out of order -> scoring must keep smallest id ('dev:1', not 'dev:9')
            {
                "id": "dev:9",
                "source_dataset": "devign",
                "source_split": "validation",
                "project": "FFmpeg",
                "commit": "8" * 40,
                "function_code": "void ff_2() { int a = 1; }",
                "label": 0,
            },
            {
                "id": "dev:1",
                "source_dataset": "devign",
                "source_split": "validation",
                "project": "FFmpeg",
                "commit": "c" * 40,
                "function_code": "void ff_2() { int a = 1; }",
                "label": 0,
            },
            {
                "id": "dev:2",
                "source_dataset": "devign",
                "source_split": "test",
                "project": "FFmpeg",
                "commit": "8" * 40,
                "function_code": "void ff_3() { int b = 2; }",
                "label": 1,
            },
            # Intra-Devign conflict hash: in devign_purge, excluded from devign_scoring
            {
                "id": "dev:3",
                "source_dataset": "devign",
                "source_split": "train",
                "project": "FFmpeg",
                "commit": "9" * 40,
                "function_code": "void ff_conflict() {}",
                "label": 0,
            },
            {
                "id": "dev:4",
                "source_dataset": "devign",
                "source_split": "validation",
                "project": "FFmpeg",
                "commit": "9" * 40,
                "function_code": "void ff_conflict() {}",
                "label": 1,
            },
            {
                "id": "dev:5",
                "source_dataset": "devign",
                "source_split": "test",
                "project": "qemu",
                "commit": c_dev_qm,
                "function_code": "void qm_1() {}",
                "label": 0,
            },
            {
                "id": "dev:6",
                "source_dataset": "devign",
                "source_split": "train",
                "project": "qemu",
                "commit": "a" * 40,
                "function_code": "void qm_2() {}",
                "label": 1,
            },
        ],
    )
    _write_rows(
        proc / "primevul.parquet",
        [
            # Two projects share commit c_train_1 -> distinct (project, commit) groups
            {
                "id": "pv:tr:1",
                "source_dataset": "primevul",
                "source_split": "train",
                "project": "openssl",
                "commit": c_train_1,
                "function_code": "int shared_ab() { return 1; }",
                "label": 1,
            },
            {
                "id": "pv:tr:2",
                "source_dataset": "primevul",
                "source_split": "train",
                "project": "openssl",
                "commit": c_train_1,
                "function_code": "int pv_only_1() { return 2; }",
                "label": 0,
            },
            {
                "id": "pv:tr:3",
                "source_dataset": "primevul",
                "source_split": "train",
                "project": "FFmpeg",
                "commit": c_train_2,
                "function_code": "void pv_ff_other() { int z = 9; }",
                "label": 0,
            },
            {
                "id": "pv:val:1",
                "source_dataset": "primevul",
                "source_split": "validation",
                "project": "curl",
                "commit": c_pv_val,
                "function_code": "void eval_val_fn() {}",
                "label": 1,
            },
            {
                "id": "pv:test:1",
                "source_dataset": "primevul",
                "source_split": "test",
                "project": "tar",
                "commit": c_pv_test,
                "function_code": "void eval_test_fn() {}",
                "label": 0,
            },
        ],
    )
    _write_rows(
        proc / "bigvul.parquet",
        [
            {
                "id": "bv:tr:1",
                "source_dataset": "bigvul",
                "source_split": "train",
                "project": "openssl",
                "commit": "b" * 40,
                "function_code": "int   shared_ab() { return 1; }",
                "label": 1,
            },
            {
                "id": "bv:tr:2",
                "source_dataset": "bigvul",
                "source_split": "train",
                "project": "linux",
                "commit": c_bv_only,
                "function_code": "void bv_net_new() { int y = 3; }",
                "label": 0,
            },
        ],
    )


class SplitsTests(unittest.TestCase):
    def test_tracks_devign_option_a_hash_grouping_and_secondary_splits(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _setup_synthetic_workspace(root)

            clean.run_cleaning(root)
            rc = splits.main(["--seed", "42", "--dev-small-fraction", "0.5"], repo_root=root)
            self.assertEqual(rc, 0)

            splits_dir = root / "ml" / "data" / "splits"
            eval_manifest = json.loads((splits_dir / "eval_manifest.json").read_text(encoding="utf-8"))
            self.assertNotIn("generated_utc", eval_manifest)

            # Devign Option A: purge holds all 8 rows (6 unique hashes, 7 (hash, label) pairs); scoring holds 5 clean rows (smallest id 'dev:1')
            self.assertEqual(eval_manifest["eval_sets"]["devign_purge"]["row_count"], 8)
            self.assertEqual(eval_manifest["eval_sets"]["devign_purge"]["unique_hash_count"], 6)
            self.assertEqual(eval_manifest["eval_sets"]["devign_purge"]["unique_hash_label_count"], 7)
            self.assertEqual(eval_manifest["eval_sets"]["devign_scoring"]["row_count"], 5)
            scoring_ids = {r["id"] for r in splits._read_track_rows(splits_dir / "devign_scoring_ids.tsv")}
            self.assertEqual(scoring_ids, {"dev:0", "dev:1", "dev:2", "dev:5", "dev:6"})

            manifest = json.loads((splits_dir / "splits_manifest.json").read_text(encoding="utf-8"))
            self.assertNotIn("generated_utc", manifest)
            tracks = manifest["tracks"]

            self.assertEqual(tracks["track_a_primevul"]["rows"], 3)
            self.assertEqual(tracks["track_b_combined"]["bigvul_cross_pool_dedup_removed"], 1)
            self.assertEqual(tracks["track_b_combined"]["rows"], 4)
            tb_ids = {r["id"] for r in splits._read_track_rows(splits_dir / "track_b_combined.tsv")}
            self.assertIn("pv:tr:1", tb_ids)
            self.assertNotIn("bv:tr:1", tb_ids)

            self.assertEqual(tracks["track_c_primevul_no_devign_projects"]["rows"], 2)
            self.assertEqual(tracks["track_c_combined_no_devign_projects"]["rows"], 3)

            # Track D sampled strictly by (project, normalized_commit) group
            td_rows = splits._read_track_rows(splits_dir / "track_d_dev_small.tsv")
            ta_rows = splits._read_track_rows(splits_dir / "track_a_primevul.tsv")
            td_groups = {splits._group_key(r["project"], r["commit"]) for r in td_rows}
            expected_td = [
                r for r in ta_rows if splits._group_key(r["project"], r["commit"]) in td_groups
            ]
            self.assertEqual(len(td_rows), len(expected_td))

            sec = json.loads((splits_dir / "secondary_devign_splits.json").read_text(encoding="utf-8"))
            self.assertNotIn("generated_utc", sec)
            self.assertEqual(sec["total_clean_devign_rows"], 5)
            self.assertEqual(sec["projects"]["ffmpeg"]["clean_all"]["rows"], 3)
            self.assertEqual(sec["projects"]["qemu"]["clean_all"]["rows"], 2)

    def test_two_runs_produce_byte_identical_outputs_and_checksums(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _setup_synthetic_workspace(root)
            clean.run_cleaning(root)

            splits.main(["--seed", "42"], repo_root=root)
            splits_dir = root / "ml" / "data" / "splits"
            run1_bytes = {
                p.name: p.read_bytes() for p in sorted(splits_dir.iterdir()) if p.is_file()
            }

            splits.main(["--seed", "42"], repo_root=root)
            run2_bytes = {
                p.name: p.read_bytes() for p in sorted(splits_dir.iterdir()) if p.is_file()
            }
            self.assertEqual(set(run1_bytes.keys()), set(run2_bytes.keys()))
            for fname, b1 in run1_bytes.items():
                self.assertEqual(b1, run2_bytes[fname], f"File {fname} differed across runs.")

    def test_immutability_exact_once_ids_and_purge_leak_checks_fail_on_tampering(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _setup_synthetic_workspace(root)
            clean.run_cleaning(root)
            splits.main(["--seed", "42"], repo_root=root)

            splits_dir = root / "ml" / "data" / "splits"
            clean_dir = root / "ml" / "data" / "clean"

            # 1. Tamper eval TSV -> checksum mismatch
            eval_tsv = splits_dir / "eval_hashes_primevul_test.tsv"
            orig_tsv = eval_tsv.read_bytes()
            eval_tsv.write_bytes(orig_tsv + b"0" * 64 + b"\t0\n")
            with self.assertRaisesRegex(
                AssertionError,
                r"Eval list file eval_hashes_primevul_test\.tsv differs from hash_list_sha256 in eval_manifest\.json\.",
            ):
                splits.verify_eval_manifest_and_track_isolation(root)
            eval_tsv.write_bytes(orig_tsv)

            # 2. Tamper eval_manifest.json -> checksum mismatch
            manifest_path = splits_dir / "eval_manifest.json"
            orig_manifest_bytes = manifest_path.read_bytes()
            tampered = json.loads(orig_manifest_bytes.decode("utf-8"))
            tampered["eval_sets"]["primevul_test"]["hash_list_sha256"] = "0" * 64
            manifest_path.write_bytes((json.dumps(tampered, indent=2) + "\n").encode("utf-8"))
            with self.assertRaisesRegex(
                AssertionError,
                r"Eval manifest immutability check failed for primevul_test\.hash_list_sha256",
            ):
                splits.verify_eval_manifest_and_track_isolation(root)
            manifest_path.write_bytes(orig_manifest_bytes)

            # 3. Duplicate ID inside track_a (with matching manifest row count) fails exact-once check
            ta_path = splits_dir / "track_a_primevul.tsv"
            orig_ta = ta_path.read_bytes()
            splits_manifest_path = splits_dir / "splits_manifest.json"
            orig_sm_bytes = splits_manifest_path.read_bytes()
            ta_lines = orig_ta.decode("utf-8").split("\n")
            dup_line = ta_lines[1] + "\n"
            sm_tampered = json.loads(orig_sm_bytes.decode("utf-8"))
            sm_tampered["tracks"]["track_a_primevul"]["rows"] += 1
            splits_manifest_path.write_bytes((json.dumps(sm_tampered, indent=2) + "\n").encode("utf-8"))
            ta_path.write_bytes(orig_ta + dup_line.encode("utf-8"))
            with self.assertRaisesRegex(
                AssertionError,
                r"Duplicate row ID 'pv:tr:1' inside track 'track_a_primevul'\.",
            ):
                splits.verify_eval_manifest_and_track_isolation(root)
            ta_path.write_bytes(orig_ta)
            splits_manifest_path.write_bytes(orig_sm_bytes)

            # 4. Track referencing nonexistent clean ID fails exact-once check
            fake_line = "pv:missing:999\tprimevul\ttrain\tlinux\t" + ("e" * 40) + "\t0\n"
            sm_tampered = json.loads(orig_sm_bytes.decode("utf-8"))
            sm_tampered["tracks"]["track_a_primevul"]["rows"] += 1
            splits_manifest_path.write_bytes((json.dumps(sm_tampered, indent=2) + "\n").encode("utf-8"))
            ta_path.write_bytes(orig_ta + fake_line.encode("utf-8"))
            with self.assertRaisesRegex(
                AssertionError,
                r"Track 'track_a_primevul' row ID 'pv:missing:999' missing from clean 'primevul' Parquet\.",
            ):
                splits.verify_eval_manifest_and_track_isolation(root)
            ta_path.write_bytes(orig_ta)
            splits_manifest_path.write_bytes(orig_sm_bytes)

            # 5. Clean Parquet containing duplicate ID fails exact-once check
            pv_clean_path = clean_dir / "primevul_train_clean.parquet"
            orig_pv_table = pq.read_table(pv_clean_path)
            dup_row = pa.Table.from_pylist([orig_pv_table.to_pylist()[0]], schema=COMMON_SCHEMA)
            pq.write_table(pa.concat_tables([orig_pv_table, dup_row]), pv_clean_path)
            with self.assertRaisesRegex(
                AssertionError,
                r"Duplicate IDs in clean Parquet .*primevul_train_clean\.parquet.*'pv:tr:1'",
            ):
                splits.verify_eval_manifest_and_track_isolation(root)
            pq.write_table(orig_pv_table, pv_clean_path)

            # 6. New unique-ID row overlapping devign_purge conflict commit fails commit-leak check
            leak_row = {
                "id": "pv:tr:leak_conflict",
                "source_dataset": "primevul",
                "source_split": "train",
                "project": "FFmpeg",
                "commit": "9" * 40,
                "language": "c",
                "function_code": "void unique_non_eval_fn_999() { int x = 777; }",
                "label": 1,
                "cve_id": None,
                "date": None,
                "cwe_ids": None,
            }
            pq.write_table(
                pa.concat_tables([orig_pv_table, pa.Table.from_pylist([leak_row], schema=COMMON_SCHEMA)]),
                pv_clean_path,
            )
            sm_tampered = json.loads(orig_sm_bytes.decode("utf-8"))
            sm_tampered["tracks"]["track_a_primevul"]["rows"] += 1
            splits_manifest_path.write_bytes((json.dumps(sm_tampered, indent=2) + "\n").encode("utf-8"))
            conflict_leak_line = "pv:tr:leak_conflict\tprimevul\ttrain\tFFmpeg\t" + ("9" * 40) + "\t1\n"
            ta_path.write_bytes(orig_ta + conflict_leak_line.encode("utf-8"))
            with self.assertRaisesRegex(
                AssertionError,
                r"Eval commit leak in 'track_a_primevul' row 'pv:tr:leak_conflict'",
            ):
                splits.verify_eval_manifest_and_track_isolation(root)
            ta_path.write_bytes(orig_ta)
            pq.write_table(orig_pv_table, pv_clean_path)
            splits_manifest_path.write_bytes(orig_sm_bytes)

            verified = splits.verify_eval_manifest_and_track_isolation(root)
            self.assertTrue(verified["devign_scoring_subset_of_purge"])
            self.assertTrue(verified["track_relationships_verified"])
            self.assertEqual(verified["tracks"]["track_a_primevul"]["leaks"], 0)

    def test_eval_manifest_freeze_once_aborts_on_drift_and_allows_refreeze_with_warning(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _setup_synthetic_workspace(root)
            clean.run_cleaning(root)

            splits.main(["--seed", "42"], repo_root=root)
            manifest_path = root / "ml" / "data" / "splits" / "eval_manifest.json"
            frozen_bytes = manifest_path.read_bytes()

            # Re-running cleanly without drift succeeds and leaves frozen eval_manifest.json untouched
            self.assertEqual(splits.main(["--seed", "42"], repo_root=root), 0)
            self.assertEqual(manifest_path.read_bytes(), frozen_bytes)

            # Adding an eval row in processed/ causes drift -> freeze-once aborts loudly without --refreeze
            pv_path = root / "ml" / "data" / "processed" / "primevul.parquet"
            orig_pv = pq.read_table(pv_path)
            extra_val = pa.Table.from_pylist(
                [
                    {
                        "id": "pv:val:2",
                        "source_dataset": "primevul",
                        "source_split": "validation",
                        "project": "curl",
                        "commit": "f" * 40,
                        "language": "c",
                        "function_code": "void eval_val_added() {}",
                        "label": 0,
                        "cve_id": None,
                        "date": None,
                        "cwe_ids": None,
                    }
                ],
                schema=COMMON_SCHEMA,
            )
            pq.write_table(pa.concat_tables([orig_pv, extra_val]), pv_path)
            clean.run_cleaning(root)

            with self.assertRaisesRegex(
                RuntimeError,
                r"Frozen eval_manifest\.json differs from rebuilt eval sets.*--refreeze",
            ):
                splits.main(["--seed", "42"], repo_root=root)
            self.assertEqual(manifest_path.read_bytes(), frozen_bytes)

            # Explicit --refreeze prints a warning to stderr and rewrites eval_manifest.json
            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                rc = splits.main(["--seed", "42", "--refreeze"], repo_root=root)
            self.assertEqual(rc, 0)
            self.assertIn("WARNING: --refreeze", stderr_buf.getvalue())
            updated = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(updated["eval_sets"]["primevul_validation"]["row_count"], 2)

    def test_verify_renormalizes_messy_track_commits_and_enforces_track_relationships(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _setup_synthetic_workspace(root)

            # Full pipeline check with both an eval-colliding and non-eval '<sha>#diff-x' commit in processed train
            pv_path = root / "ml" / "data" / "processed" / "primevul.parquet"
            orig_pv = pq.read_table(pv_path)
            messy_rows = pa.Table.from_pylist(
                [
                    {
                        "id": "pv:tr:messy_eval",
                        "source_dataset": "primevul",
                        "source_split": "train",
                        "project": "tar",
                        "commit": ("2" * 40) + "#diff-eval",
                        "language": "c",
                        "function_code": "void unique_messy_eval_leak() { int v = 11; }",
                        "label": 0,
                        "cve_id": None,
                        "date": None,
                        "cwe_ids": None,
                    },
                    {
                        "id": "pv:tr:messy_ok",
                        "source_dataset": "primevul",
                        "source_split": "train",
                        "project": "openssl",
                        "commit": ("5" * 40) + "#diff-x",
                        "language": "c",
                        "function_code": "void unique_messy_train_ok() { int v = 22; }",
                        "label": 0,
                        "cve_id": None,
                        "date": None,
                        "cwe_ids": None,
                    },
                ],
                schema=COMMON_SCHEMA,
            )
            pq.write_table(pa.concat_tables([orig_pv, messy_rows]), pv_path)
            clean.run_cleaning(root)
            self.assertEqual(splits.main(["--seed", "42"], repo_root=root), 0)

            splits_dir = root / "ml" / "data" / "splits"
            clean_dir = root / "ml" / "data" / "clean"
            ta_path = splits_dir / "track_a_primevul.tsv"
            ta_rows = {r["id"]: r for r in splits._read_track_rows(ta_path)}
            self.assertNotIn("pv:tr:messy_eval", ta_rows)
            self.assertEqual(ta_rows["pv:tr:messy_ok"]["commit"], "5" * 40)

            # Direct verify check: messy '<eval_sha>#diff-x' in both clean parquet and track_a still triggers commit leak
            pv_clean_path = clean_dir / "primevul_train_clean.parquet"
            bv_clean_path = clean_dir / "bigvul_clean.parquet"
            splits_manifest_path = splits_dir / "splits_manifest.json"
            orig_pv_clean = pq.read_table(pv_clean_path)
            orig_bv_clean = pq.read_table(bv_clean_path)
            orig_ta = ta_path.read_bytes()
            orig_sm = splits_manifest_path.read_bytes()

            messy_leak_commit = ("2" * 40) + "#diff-x"
            messy_leak_row = {
                "id": "pv:tr:messy_direct",
                "source_dataset": "primevul",
                "source_split": "train",
                "project": "tar",
                "commit": messy_leak_commit,
                "language": "c",
                "function_code": "void direct_messy_fn() { int z = 91; }",
                "label": 0,
                "cve_id": None,
                "date": None,
                "cwe_ids": None,
            }
            pq.write_table(
                pa.concat_tables([orig_pv_clean, pa.Table.from_pylist([messy_leak_row], schema=COMMON_SCHEMA)]),
                pv_clean_path,
            )
            sm = json.loads(orig_sm.decode("utf-8"))
            sm["tracks"]["track_a_primevul"]["rows"] += 1
            splits_manifest_path.write_bytes((json.dumps(sm, indent=2) + "\n").encode("utf-8"))
            ta_path.write_bytes(
                orig_ta + f"pv:tr:messy_direct\tprimevul\ttrain\ttar\t{messy_leak_commit}\t0\n".encode("utf-8")
            )
            with self.assertRaisesRegex(
                AssertionError,
                r"Eval commit leak in 'track_a_primevul' row 'pv:tr:messy_direct'",
            ):
                splits.verify_eval_manifest_and_track_isolation(root)
            ta_path.write_bytes(orig_ta)
            pq.write_table(orig_pv_clean, pv_clean_path)
            splits_manifest_path.write_bytes(orig_sm)

            # Cross-track relationship guards (Req 4)
            # a) Track D not a subset of Track A
            td_path = splits_dir / "track_d_dev_small.tsv"
            orig_td = td_path.read_bytes()
            tb_path = splits_dir / "track_b_combined.tsv"
            orig_tb = tb_path.read_bytes()
            tc_pv_path = splits_dir / "track_c_primevul_no_devign_projects.tsv"
            orig_tc_pv = tc_pv_path.read_bytes()
            tc_comb_path = splits_dir / "track_c_combined_no_devign_projects.tsv"
            orig_tc_comb = tc_comb_path.read_bytes()

            bv_only_line = "bv:tr:2\tbigvul\ttrain\tlinux\t" + ("7" * 40) + "\t0\n"
            sm = json.loads(orig_sm.decode("utf-8"))
            sm["tracks"]["track_d_dev_small"]["rows"] += 1
            splits_manifest_path.write_bytes((json.dumps(sm, indent=2) + "\n").encode("utf-8"))
            td_path.write_bytes(orig_td + bv_only_line.encode("utf-8"))
            with self.assertRaisesRegex(AssertionError, r"Track D is not a subset of Track A"):
                splits.verify_eval_manifest_and_track_isolation(root)
            td_path.write_bytes(orig_td)
            splits_manifest_path.write_bytes(orig_sm)

            # b) Track C (primevul) not a subset of Track A
            sm = json.loads(orig_sm.decode("utf-8"))
            sm["tracks"]["track_c_primevul_no_devign_projects"]["rows"] += 1
            splits_manifest_path.write_bytes((json.dumps(sm, indent=2) + "\n").encode("utf-8"))
            tc_pv_path.write_bytes(orig_tc_pv + bv_only_line.encode("utf-8"))
            with self.assertRaisesRegex(
                AssertionError, r"Track C \(primevul\) is not a subset of Track A"
            ):
                splits.verify_eval_manifest_and_track_isolation(root)
            tc_pv_path.write_bytes(orig_tc_pv)
            splits_manifest_path.write_bytes(orig_sm)

            # c) Track C (combined) not a subset of Track B (remove bv:tr:2 from Track B so Track C holds an ID outside Track B)
            tb_lines = orig_tb.decode("utf-8").split("\n")
            tb_without_bv2 = "\n".join(l for l in tb_lines if not l.startswith("bv:tr:2\t"))
            sm = json.loads(orig_sm.decode("utf-8"))
            sm["tracks"]["track_b_combined"]["rows"] -= 1
            splits_manifest_path.write_bytes((json.dumps(sm, indent=2) + "\n").encode("utf-8"))
            tb_path.write_bytes(tb_without_bv2.encode("utf-8"))
            with self.assertRaisesRegex(
                AssertionError, r"Track C \(combined\) is not a subset of Track B"
            ):
                splits.verify_eval_manifest_and_track_isolation(root)
            tb_path.write_bytes(orig_tb)
            splits_manifest_path.write_bytes(orig_sm)

            # d) Track B missing a Track A row (drop pv:tr:3 from both Track B and Track C combined)
            tb_without_pv3 = "\n".join(l for l in orig_tb.decode("utf-8").split("\n") if not l.startswith("pv:tr:3\t"))
            sm = json.loads(orig_sm.decode("utf-8"))
            sm["tracks"]["track_b_combined"]["rows"] -= 1
            splits_manifest_path.write_bytes((json.dumps(sm, indent=2) + "\n").encode("utf-8"))
            tb_path.write_bytes(tb_without_pv3.encode("utf-8"))
            with self.assertRaisesRegex(
                AssertionError, r"Track B does not contain all of Track A"
            ):
                splits.verify_eval_manifest_and_track_isolation(root)
            tb_path.write_bytes(orig_tb)
            splits_manifest_path.write_bytes(orig_sm)

            # e) Track B extra row outside Track A must be BigVul only
            extra_pv = {
                "id": "pv:tr:extra_not_in_a",
                "source_dataset": "primevul",
                "source_split": "train",
                "project": "openssl",
                "commit": "5" * 40,
                "language": "c",
                "function_code": "void extra_pv_for_b() { int q = 88; }",
                "label": 0,
                "cve_id": None,
                "date": None,
                "cwe_ids": None,
            }
            pq.write_table(
                pa.concat_tables([orig_pv_clean, pa.Table.from_pylist([extra_pv], schema=COMMON_SCHEMA)]),
                pv_clean_path,
            )
            sm = json.loads(orig_sm.decode("utf-8"))
            sm["tracks"]["track_b_combined"]["rows"] += 1
            splits_manifest_path.write_bytes((json.dumps(sm, indent=2) + "\n").encode("utf-8"))
            tb_path.write_bytes(
                orig_tb + ("pv:tr:extra_not_in_a\tprimevul\ttrain\topenssl\t" + ("5" * 40) + "\t0\n").encode("utf-8")
            )
            with self.assertRaisesRegex(
                AssertionError, r"Track B extra rows outside Track A must be BigVul only"
            ):
                splits.verify_eval_manifest_and_track_isolation(root)
            tb_path.write_bytes(orig_tb)
            pq.write_table(orig_pv_clean, pv_clean_path)
            splits_manifest_path.write_bytes(orig_sm)

            # f) Track B BigVul row sharing normalized hash with Track A
            dup_bv = {
                "id": "bv:tr:dup_hash",
                "source_dataset": "bigvul",
                "source_split": "train",
                "project": "openssl",
                "commit": "b" * 40,
                "language": "c",
                "function_code": "int   shared_ab()   { return 1; }",
                "label": 1,
                "cve_id": None,
                "date": None,
                "cwe_ids": None,
            }
            pq.write_table(
                pa.concat_tables([orig_bv_clean, pa.Table.from_pylist([dup_bv], schema=COMMON_SCHEMA)]),
                bv_clean_path,
            )
            sm = json.loads(orig_sm.decode("utf-8"))
            sm["tracks"]["track_b_combined"]["rows"] += 1
            splits_manifest_path.write_bytes((json.dumps(sm, indent=2) + "\n").encode("utf-8"))
            tb_path.write_bytes(
                orig_tb + ("bv:tr:dup_hash\tbigvul\ttrain\topenssl\t" + ("b" * 40) + "\t1\n").encode("utf-8")
            )
            with self.assertRaisesRegex(
                AssertionError, r"Track B BigVul row shares normalized hash with Track A"
            ):
                splits.verify_eval_manifest_and_track_isolation(root)
            tb_path.write_bytes(orig_tb)
            pq.write_table(orig_bv_clean, bv_clean_path)
            splits_manifest_path.write_bytes(orig_sm)

            # Verify _read_track_rows uses split('\n') rather than splitlines() (does not break on \u2028)
            tsv_probe = splits_dir / "probe.tsv"
            tsv_probe.write_bytes(
                "id\tsource_dataset\tsource_split\tproject\tcommit\tlabel\n"
                "id1\tprimevul\ttrain\tproj\u2028name\taaaa\t0\n".encode("utf-8")
            )
            probe_rows = splits._read_track_rows(tsv_probe)
            self.assertEqual(len(probe_rows), 1)
            self.assertEqual(probe_rows[0]["project"], "proj\u2028name")
            tsv_probe.unlink()

            tc_comb_path.write_bytes(orig_tc_comb)
            verified = splits.verify_eval_manifest_and_track_isolation(root)
            self.assertTrue(verified["track_relationships_verified"])
            self.assertEqual(verified["tracks"]["track_a_primevul"]["leaks"], 0)
