from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from vulnformer.data import overlap
from vulnformer.data.common import COMMON_SCHEMA


def _write_processed_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    formatted = [
        {
            "id": str(row.get("id", f"row:{idx}")),
            "source_dataset": str(row["source_dataset"]),
            "source_split": str(row["source_split"]),
            "project": str(row.get("project", "proj")),
            "commit": str(row.get("commit", "a" * 40)),
            "language": "c",
            "function_code": str(row["function_code"]),
            "label": int(row["label"]),
            "cve_id": None,
            "date": None,
            "cwe_ids": None,
        }
        for idx, row in enumerate(rows)
    ]
    pq.write_table(pa.Table.from_pylist(formatted, schema=COMMON_SCHEMA), path)


class OverlapTests(unittest.TestCase):
    def test_normalize_and_hash_ignores_whitespace_and_skips_empty(self) -> None:
        code_a = "static int f(int x)\r\n{\n\treturn x + 1;\n}"
        code_b = "static   int f(int x) { return x + 1; }"
        self.assertEqual(overlap.normalize_code(code_a), overlap.normalize_code(code_b))
        self.assertEqual(
            overlap.hash_normalized_code(code_a),
            overlap.hash_normalized_code(code_b),
        )
        self.assertIsNone(overlap.hash_normalized_code(None))
        self.assertIsNone(overlap.hash_normalized_code(" \n\t "))

    def test_within_dataset_duplicates_split_overlap_and_label_conflicts(self) -> None:
        with TemporaryDirectory() as tmp:
            pq_path = Path(tmp) / "sample.parquet"
            _write_processed_parquet(
                pq_path,
                [
                    {
                        "source_dataset": "sample",
                        "source_split": "train",
                        "function_code": "void a() { free(p); }",
                        "label": 1,
                    },
                    {
                        "source_dataset": "sample",
                        "source_split": "validation",
                        "function_code": "void a()\n{\n\tfree(p);\n}",
                        "label": 1,
                    },
                    {
                        "source_dataset": "sample",
                        "source_split": "train",
                        "function_code": "int b() { return 0; }",
                        "label": 0,
                    },
                    {
                        "source_dataset": "sample",
                        "source_split": "train",
                        "function_code": "int b() { return 0; }",
                        "label": 1,
                    },
                    {
                        "source_dataset": "sample",
                        "source_split": "test",
                        "function_code": "   \t  ",
                        "label": 0,
                    },
                ],
            )
            report = overlap.analyze_cross_dataset_overlap({"sample": pq_path})
            stats = report["datasets"]["sample"]
            self.assertEqual(stats["total_rows"], 5)
            self.assertEqual(stats["non_empty_rows"], 4)
            self.assertEqual(stats["empty_rows"], 1)
            self.assertEqual(stats["unique_hashes"], 2)
            self.assertEqual(stats["within_dataset_duplicate_rows"], 2)
            self.assertEqual(stats["conflicting_label_hashes"], 1)
            self.assertEqual(
                stats["within_dataset_split_overlap_unique_hashes"]["train_vs_validation"],
                1,
            )

    def test_pairwise_overlap_row_exposure_split_matrix_and_union_conflicts(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_devign = root / "devign.parquet"
            p_bigvul = root / "bigvul.parquet"
            p_primevul = root / "primevul.parquet"

            shared_all = "void copy(char *d, char *s) { strcpy(d, s); }"
            shared_bp = "int check(int n) { return n > 0; }"
            ambig_bv = "void ambig() { x++; }"

            _write_processed_parquet(
                p_devign,
                [
                    {
                        "source_dataset": "devign",
                        "source_split": "train",
                        "function_code": shared_all,
                        "label": 1,
                    },
                    {
                        "source_dataset": "devign",
                        "source_split": "test",
                        "function_code": "void devign_only() {}",
                        "label": 0,
                    },
                ],
            )
            _write_processed_parquet(
                p_bigvul,
                [
                    {
                        "source_dataset": "bigvul",
                        "source_split": "train",
                        "function_code": shared_all,
                        "label": 1,
                    },
                    {
                        "source_dataset": "bigvul",
                        "source_split": "train",
                        "function_code": shared_bp,
                        "label": 0,
                    },
                    {
                        "source_dataset": "bigvul",
                        "source_split": "validation",
                        "function_code": "int\tcheck(int n)\n{\nreturn n > 0;\n}",
                        "label": 0,
                    },
                    {
                        "source_dataset": "bigvul",
                        "source_split": "train",
                        "function_code": ambig_bv,
                        "label": 0,
                    },
                    {
                        "source_dataset": "bigvul",
                        "source_split": "train",
                        "function_code": ambig_bv,
                        "label": 1,
                    },
                ],
            )
            _write_processed_parquet(
                p_primevul,
                [
                    {
                        "source_dataset": "primevul",
                        "source_split": "test",
                        "function_code": "void copy(char *d, char *s)\n{\n  strcpy(d, s);\n}",
                        "label": 0,
                    },
                    {
                        "source_dataset": "primevul",
                        "source_split": "test",
                        "function_code": shared_bp,
                        "label": 0,
                    },
                    {
                        "source_dataset": "primevul",
                        "source_split": "train",
                        "function_code": ambig_bv,
                        "label": 1,
                    },
                ],
            )

            report = overlap.analyze_cross_dataset_overlap(
                {
                    "devign": p_devign,
                    "bigvul": p_bigvul,
                    "primevul": p_primevul,
                }
            )
            bp = report["pairwise"]["bigvul_vs_primevul"]
            self.assertEqual(bp["shared_unique_hashes"], 3)
            self.assertEqual(bp["rows_in_bigvul_matching_primevul"], 5)
            self.assertEqual(bp["rows_in_primevul_matching_bigvul"], 3)
            lbl = bp["label_breakdown_on_shared_hashes"]
            self.assertEqual(lbl["agreed_label_0"], 1)
            self.assertEqual(lbl["disagreed_opposite_labels"], 1)
            self.assertEqual(lbl["ambiguous_multi_label_within_dataset"], 1)
            # Union catches both opposite disagreements AND intra-dataset ambiguous shared hashes
            self.assertEqual(lbl["union_conflicting_labels"], 2)
            self.assertEqual(bp["split_overlap_unique_hashes"]["train"]["test"], 2)
            self.assertEqual(bp["split_overlap_unique_hashes"]["validation"]["test"], 1)
            self.assertEqual(
                report["global_summary"]["shared_across_all_datasets_unique_hashes"],
                1,
            )

    def test_audit_bigvul_before_after_partitions_all_cases(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_dir = root / "missing"
            self.assertFalse(overlap.audit_bigvul_before_after(missing_dir)["available"])

            raw_dir = root / "bigvul" / "data"
            raw_dir.mkdir(parents=True)
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "func_before": "int f() { return 1; }",
                            "func_after": "int f() { return 1; }",
                            "vul": 0,
                        },
                        {
                            "func_before": "int g()\n{ return 2; }",
                            "func_after": "int g() { return 2; }",
                            "vul": 0,
                        },
                        {
                            "func_before": "int h() { return 3; }",
                            "func_after": None,
                            "vul": 0,
                        },
                        {
                            "func_before": "strcpy(a, b);",
                            "func_after": "strncpy(a, b, sizeof(a) - 1);",
                            "vul": 1,
                        },
                    ]
                ),
                raw_dir / "train.parquet",
            )

            audit = overlap.audit_bigvul_before_after(root / "bigvul")
            self.assertTrue(audit["available"])
            self.assertEqual(audit["by_vul_label"]["vul_0"]["identical_exact"], 1)
            self.assertEqual(audit["by_vul_label"]["vul_0"]["differ_whitespace_only"], 1)
            self.assertEqual(audit["by_vul_label"]["vul_0"]["identical_after_normalization"], 2)
            self.assertEqual(audit["by_vul_label"]["vul_0"]["missing_func_after"], 1)
            self.assertEqual(audit["by_vul_label"]["vul_1"]["differ_code"], 1)
            self.assertEqual(audit["by_vul_label"]["vul_1"]["identical_after_normalization"], 0)

    def test_unknown_split_name_raises(self) -> None:
        with TemporaryDirectory() as tmp:
            pq_path = Path(tmp) / "bad.parquet"
            _write_processed_parquet(
                pq_path,
                [
                    {
                        "source_dataset": "bad",
                        "source_split": "valid",
                        "function_code": "int x;",
                        "label": 0,
                    }
                ],
            )
            with self.assertRaises(ValueError):
                overlap.collect_dataset_hashes("bad", pq_path)
