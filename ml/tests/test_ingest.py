from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "ml" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vulnformer.data import ingest


class IngestTests(unittest.TestCase):
    def test_parse_binary_label_and_language_inference(self) -> None:
        self.assertEqual(ingest._parse_binary_label(True), 1)
        self.assertEqual(ingest._parse_binary_label(False), 0)
        self.assertEqual(ingest._parse_binary_label("1"), 1)
        self.assertEqual(ingest._parse_binary_label(0.0), 0)
        with self.assertRaises(ValueError):
            ingest._parse_binary_label(None)
        with self.assertRaises(ValueError):
            ingest._parse_binary_label(2)

        self.assertEqual(ingest.infer_c_cpp_language("src/net/socket.c"), "c")
        self.assertEqual(ingest.infer_c_cpp_language("core/parser.cpp"), "cpp")
        self.assertEqual(ingest.infer_c_cpp_language("include/defs.h"), "c/c++")

    def test_select_primevul_files_ignores_paired_variants(self) -> None:
        files = [
            "README.md",
            "primevul_train_paired.jsonl",
            "primevul_train.jsonl",
            "primevul_valid_paired.jsonl",
            "primevul_valid.jsonl",
            "primevul_test_paired.jsonl",
            "primevul_test.jsonl",
        ]
        selected = ingest.select_primevul_files(files)
        self.assertEqual(
            selected,
            {
                "train": "primevul_train.jsonl",
                "validation": "primevul_valid.jsonl",
                "test": "primevul_test.jsonl",
            },
        )

    def test_ingest_devign_parquet_to_common_schema(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_path = root / "train.parquet"
            val_path = root / "validation.parquet"
            out_path = root / "devign.parquet"

            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "id": 1,
                            "func": "void f() { memcpy(a, b, n); }",
                            "target": True,
                            "project": "qemu",
                            "commit_id": "abc111",
                        },
                        {
                            "id": 2,
                            "func": "int g() { return 0; }",
                            "target": False,
                            "project": "ffmpeg",
                            "commit_id": "def222",
                        },
                    ]
                ),
                train_path,
            )
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "id": 3,
                            "func": "",
                            "target": False,
                            "project": "qemu",
                            "commit_id": "ghi333",
                        }
                    ]
                ),
                val_path,
            )

            stats = ingest.ingest_devign_files(
                {"train": train_path, "validation": val_path},
                out_path,
                batch_size=1,
            )
            table = pq.read_table(out_path)
            self.assertEqual(table.schema, ingest.COMMON_SCHEMA)
            self.assertEqual(stats["total_rows"], 3)
            self.assertEqual(stats["label_1"], 1)
            self.assertEqual(stats["label_0"], 2)
            self.assertEqual(stats["empty_code_rows"], 1)
            self.assertEqual(stats["unique_projects"], 2)
            self.assertEqual(table.column("id").to_pylist(), [
                "devign:train:1",
                "devign:train:2",
                "devign:validation:3",
            ])

    def test_ingest_bigvul_uses_func_before_and_vul(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_path = root / "bigvul_train.parquet"
            out_path = root / "bigvul.parquet"

            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "index": 42,
                            "func_before": "char *p = malloc(n); strcpy(p, s);",
                            "func_after": "char *p = malloc(n); strncpy(p, s, n);",
                            "vul": 1,
                            "project": "chrome",
                            "commit_id": "c001",
                            "CVE ID": "CVE-2018-0001",
                            "CWE ID": "CWE-119",
                            "lang": "C++",
                        }
                    ]
                ),
                train_path,
            )

            stats = ingest.ingest_bigvul_files({"train": train_path}, out_path)
            rows = pq.read_table(out_path).to_pylist()
            self.assertEqual(stats["total_rows"], 1)
            self.assertEqual(rows[0]["function_code"], "char *p = malloc(n); strcpy(p, s);")
            self.assertEqual(rows[0]["label"], 1)
            self.assertEqual(rows[0]["cve_id"], "CVE-2018-0001")
            self.assertEqual(rows[0]["cwe_ids"], "CWE-119")
            self.assertEqual(rows[0]["language"], "cpp")

    def test_ingest_primevul_jsonl_to_common_schema(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_jsonl = root / "primevul_train.jsonl"
            out_path = root / "primevul.parquet"

            records = [
                {
                    "idx": 100,
                    "project": "openssl",
                    "commit_id": "deadbeef",
                    "file_name": "ssl/tls.c",
                    "func": "int parse() { return 1; }",
                    "target": 0,
                    "cve": None,
                    "cwe": [],
                },
                {
                    "idx": 101,
                    "project": "linux",
                    "commit_id": "cafebabe",
                    "file_name": "mm/slab.cc",
                    "func": "void alloc() { free(ptr); }",
                    "target": 1,
                    "cve": "CVE-2020-1234",
                    "cwe": ["CWE-416", "CWE-119"],
                },
            ]
            train_jsonl.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n",
                encoding="utf-8",
            )

            stats = ingest.ingest_primevul_files({"train": train_jsonl}, out_path)
            rows = pq.read_table(out_path).to_pylist()
            self.assertEqual(stats["total_rows"], 2)
            self.assertEqual(stats["label_1"], 1)
            self.assertEqual(rows[0]["language"], "c")
            self.assertIsNone(rows[0]["cwe_ids"])
            self.assertEqual(rows[1]["language"], "cpp")
            self.assertEqual(rows[1]["cwe_ids"], "CWE-416,CWE-119")


if __name__ == "__main__":
    unittest.main()