from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from vulnformer.data import clean, eda, splits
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
            "cwe_ids": row.get("cwe_ids"),
        }
        for row in rows
    ]
    pq.write_table(pa.Table.from_pylist(payload, schema=COMMON_SCHEMA), path)


def _build_synthetic_eda_workspace(root: Path) -> None:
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

    _write_rows(
        proc / "devign.parquet",
        [
            {
                "id": "dev:1",
                "source_dataset": "devign",
                "source_split": "test",
                "project": "qemu",
                "commit": "d" * 40,
                "function_code": "void devign_only() {}",
                "label": 1,
            }
        ],
    )
    _write_rows(
        proc / "bigvul.parquet",
        [
            {
                "id": "bv:1",
                "source_dataset": "bigvul",
                "source_split": "train",
                "project": "curl",
                "commit": "b" * 40,
                "function_code": "int bv_func() { return 42; }",
                "label": 1,
                "cwe_ids": "CWE-119,CWE-787",
            },
            {
                "id": "bv:2",
                "source_dataset": "bigvul",
                "source_split": "train",
                "project": "curl",
                "commit": "b" * 40,
                "function_code": "int bv_other() { int x = 1; return x; }",
                "label": 0,
            },
        ],
    )
    _write_rows(
        proc / "primevul.parquet",
        [
            # Same commit c1: near-identical vulnerable/safe pair (>=90% token overlap)
            {
                "id": "pv:tr:1",
                "source_dataset": "primevul",
                "source_split": "train",
                "project": "linux",
                "commit": "1" * 40,
                "function_code": "void copy_buf(char *dst, char *src) { int a = 1; int b = 2; memcpy(dst, src, a); }",
                "label": 1,
                "cwe_ids": '["CWE-120"]',
            },
            {
                "id": "pv:tr:2",
                "source_dataset": "primevul",
                "source_split": "train",
                "project": "linux",
                "commit": "1" * 40,
                "function_code": "void copy_buf(char *dst, char *src) { int a = 1; int b = 2; safe_memcpy(dst, src, a); }",
                "label": 0,
            },
            {
                "id": "pv:tr:3",
                "source_dataset": "primevul",
                "source_split": "train",
                "project": "openssl",
                "commit": "2" * 40,
                "function_code": "int short_fn() { return 0; }",
                "label": 0,
            },
            {
                "id": "pv:tr:4",
                "source_dataset": "primevul",
                "source_split": "train",
                "project": "openssl",
                "commit": "2" * 40,
                "function_code": "int long_vuln(int n) { char buf[64]; int i; for (i = 0; i < n; i++) buf[i] = 0; return n; }",
                "label": 1,
                "cwe_ids": "CWE-119",
            },
            {
                "id": "pv:val:1",
                "source_dataset": "primevul",
                "source_split": "validation",
                "project": "tar",
                "commit": ("3" * 40) + "#diff-val",
                "function_code": "void val_fn() { return; }",
                "label": 1,
                "cwe_ids": "CWE-416",
            },
            {
                "id": "pv:test:1",
                "source_dataset": "primevul",
                "source_split": "test",
                "project": "sqlite",
                "commit": "4" * 40,
                "function_code": "void test_only_secret() {}",
                "label": 1,
            },
        ],
    )
    clean.run_cleaning(root)
    splits.main(["--seed", "42"], repo_root=root)


class EdaTests(unittest.TestCase):
    def test_eda_inputs_never_include_test_or_devign_files_and_runs_without_them(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_eda_workspace(root)

            allowed = eda.resolve_eda_input_paths(root)
            for p in allowed.values():
                rel = p.relative_to(root).as_posix().lower()
                self.assertNotIn("test", rel)
                self.assertNotIn("devign", rel)
                self.assertNotIn("processed", rel)

            # Assert path guard fails loudly if a disallowed path is passed
            with self.assertRaisesRegex(AssertionError, r"disallowed term 'test'"):
                eda._assert_safe_eda_paths(root, [root / "ml" / "data" / "clean" / "primevul_test.parquet"])
            with self.assertRaisesRegex(AssertionError, r"disallowed term 'devign'"):
                eda._assert_safe_eda_paths(root, [root / "ml" / "data" / "clean" / "devign_eval.parquet"])

            # Runtime spy: verify every ParquetFile opened during run_eda is strictly in allowed inputs
            opened_parquets: list[Path] = []
            real_parquet_file = pq.ParquetFile

            def _spy_parquet_file(path, *args, **kwargs):
                opened_parquets.append(Path(path).resolve())
                return real_parquet_file(path, *args, **kwargs)

            # Delete test, devign, and processed files completely; EDA must still run cleanly
            (root / "ml" / "data" / "clean" / "primevul_test.parquet").unlink()
            (root / "ml" / "data" / "clean" / "devign_eval.parquet").unlink()
            (root / "ml" / "data" / "processed" / "devign.parquet").unlink()
            (root / "ml" / "data" / "processed" / "primevul.parquet").unlink()
            (root / "ml" / "data" / "processed" / "bigvul.parquet").unlink()

            with patch("vulnformer.data.eda.pq.ParquetFile", side_effect=_spy_parquet_file):
                summary = eda.run_eda(
                    root, seed=42, min_project_rows=2, spot_vuln_count=2, spot_safe_count=2
                )
            self.assertTrue(opened_parquets)
            for opened in opened_parquets:
                rel = opened.relative_to(root).as_posix().lower()
                self.assertNotIn("test", rel)
                self.assertNotIn("devign", rel)
                self.assertNotIn("processed", rel)

            self.assertNotIn("generated_utc", summary)
            self.assertEqual(set(summary["splits"].keys()), {"track_a_primevul", "track_b_combined", "primevul_validation"})
            self.assertNotIn("transformers", sys.modules)

    def test_eda_computes_regex_tokens_quantiles_projects_cwes_siblings_and_deterministic_spot_check(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _build_synthetic_eda_workspace(root)

            s1 = eda.run_eda(root, seed=42, min_project_rows=2, spot_vuln_count=3, spot_safe_count=2)
            json_bytes_1 = (root / "results" / "eda_summary.json").read_bytes()
            spot_bytes_1 = (root / "results" / "raw" / "spot_check_train_40.md").read_bytes()

            s2 = eda.run_eda(root, seed=42, min_project_rows=2, spot_vuln_count=3, spot_safe_count=2)
            self.assertEqual(s1, s2)
            self.assertEqual((root / "results" / "eda_summary.json").read_bytes(), json_bytes_1)
            self.assertEqual((root / "results" / "raw" / "spot_check_train_40.md").read_bytes(), spot_bytes_1)
            self.assertNotIn(b"\r", json_bytes_1)

            ta = s1["splits"]["track_a_primevul"]
            tb = s1["splits"]["track_b_combined"]
            val = s1["splits"]["primevul_validation"]

            self.assertEqual(ta["class_balance"]["rows"], 4)
            self.assertEqual(ta["class_balance"]["label_1"], 2)
            self.assertEqual(tb["class_balance"]["rows"], 6)
            self.assertEqual(tb["class_balance"]["label_1"], 3)
            self.assertEqual(val["class_balance"]["rows"], 1)

            # Near-identical sibling in commit 1*40 (pv:tr:1 vs pv:tr:2)
            ta_sib = ta["near_identical_safe_siblings"]
            self.assertEqual(ta_sib["positives_in_mixed_commits"], 2)
            self.assertEqual(ta_sib["positives_with_near_identical_safe_sibling_ge_80"], 1)
            self.assertAlmostEqual(ta_sib["positives_with_near_identical_safe_sibling_pct_80"], 50.0)

            # Quantile rows sum to split total
            self.assertEqual(sum(q["rows"] for q in tb["label_rate_by_length_quantile"]), 6)

            # Min project rows filter & CWE counts
            self.assertEqual(tb["projects"]["projects_meeting_min_rows"], 3)
            self.assertEqual(tb["cwe"]["positives_with_cwe"], 3)
            self.assertEqual(tb["cwe"]["top_cwes"][0]["cwe"], "CWE-119")

            # Spot check only draws from track_b (never pv:val:1 or pv:test:1 or dev:1)
            spot_ids = set(s1["spot_check"]["vulnerable_sample_ids"] + s1["spot_check"]["safe_sample_ids"])
            self.assertNotIn("pv:val:1", spot_ids)
            self.assertNotIn("pv:test:1", spot_ids)
            self.assertNotIn("dev:1", spot_ids)
