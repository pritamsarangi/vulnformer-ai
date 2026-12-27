from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from vulnformer.data import ingest
from vulnformer.data.common import COMMON_SCHEMA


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

    def test_select_primevul_and_parquet_files_raise_on_ambiguous_matches(self) -> None:
        files = [
            "README.md",
            "primevul_train_paired.jsonl",
            "primevul_train.jsonl",
            "primevul_valid.jsonl",
            "primevul_test.jsonl",
        ]
        self.assertEqual(
            ingest.select_primevul_files(files),
            {
                "train": "primevul_train.jsonl",
                "validation": "primevul_valid.jsonl",
                "test": "primevul_test.jsonl",
            },
        )
        with self.assertRaises(ValueError):
            ingest.select_primevul_files(files + ["extra/primevul_train.jsonl"])

        with self.assertRaises(ValueError):
            ingest.select_bigvul_files(
                [
                    "data/train-00000.parquet",
                    "data/train-00001.parquet",
                    "data/validation.parquet",
                    "data/test.parquet",
                ]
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
            self.assertEqual(table.schema, COMMON_SCHEMA)
            self.assertEqual(stats["total_rows"], 3)
            self.assertEqual(stats["label_1"], 1)
            self.assertEqual(stats["label_0"], 2)
            self.assertEqual(stats["empty_code_rows"], 1)
            self.assertEqual(stats["unique_projects"], 2)
            self.assertEqual(
                table.column("id").to_pylist(),
                ["devign:train:1", "devign:train:2", "devign:validation:3"],
            )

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

    def test_ingest_preserves_function_code_byte_for_byte(self) -> None:
        tricky_code = "  // http://example.com café\r\n\tint x = 0;  \n/* block\n * line */\r\n  "
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev_in = root / "devign_train.parquet"
            bv_in = root / "bv_train.parquet"
            pv_in = root / "pv_train.jsonl"

            pq.write_table(
                pa.Table.from_pylist(
                    [{"id": 1, "func": tricky_code, "target": 0, "project": "p", "commit_id": "a" * 40}]
                ),
                dev_in,
            )
            pq.write_table(
                pa.Table.from_pylist(
                    [{"index": 1, "func_before": tricky_code, "vul": 1, "project": "p", "commit_id": "b" * 40}]
                ),
                bv_in,
            )
            pv_in.write_text(
                json.dumps(
                    {
                        "idx": 1,
                        "project": "p",
                        "commit_id": "c" * 40,
                        "file_name": "a.c",
                        "func": tricky_code,
                        "target": 0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            ingest.ingest_devign_files({"train": dev_in}, root / "dev.parquet")
            ingest.ingest_bigvul_files({"train": bv_in}, root / "bv.parquet")
            ingest.ingest_primevul_files({"train": pv_in}, root / "pv.parquet")

            for out in ("dev.parquet", "bv.parquet", "pv.parquet"):
                stored = pq.read_table(root / out).to_pylist()[0]["function_code"]
                self.assertEqual(stored.encode("utf-8"), tricky_code.encode("utf-8"))

    def test_main_full_path_skip_download_and_fail_loud_guards(self) -> None:
        with TemporaryDirectory() as tmp:
            repo_root = Path(tmp)
            raw_dev = repo_root / "ml" / "data" / "raw" / "devign" / "data"
            raw_dev.mkdir(parents=True)
            processed_dir = repo_root / "ml" / "data" / "processed"
            processed_dir.mkdir(parents=True)

            for split in ("train", "validation", "test"):
                pq.write_table(
                    pa.Table.from_pylist(
                        [
                            {
                                "id": 1,
                                "func": f"int {split}_fn() {{ return 0; }}",
                                "target": 0,
                                "project": "qemu",
                                "commit_id": "a" * 40,
                            }
                        ]
                    ),
                    raw_dev / f"{split}.parquet",
                )

            # Fails loudly when no SHA was recorded for --skip-download
            with self.assertRaises(RuntimeError):
                ingest.main(["--datasets", "devign", "--skip-download"], repo_root=repo_root)

            recorded_sha = "69bd48c03223c2104342acd9a807caf61ac3efb8"
            (processed_dir / "ingestion_manifest.json").write_text(
                json.dumps({"datasets": {"devign": {"revision_sha": recorded_sha}}}),
                encoding="utf-8",
            )
            rc = ingest.main(["--datasets", "devign", "--skip-download"], repo_root=repo_root)
            self.assertEqual(rc, 0)
            manifest = json.loads((processed_dir / "ingestion_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["datasets"]["devign"]["revision_sha"], recorded_sha)
            self.assertTrue((repo_root / "ml" / "data" / "raw" / "devign" / ".revision_sha").is_file())

            # Fails loudly through CLI when commit_id is empty
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "id": 2,
                            "func": "int bad() { return 1; }",
                            "target": 1,
                            "project": "qemu",
                            "commit_id": "",
                        }
                    ]
                ),
                raw_dev / "train.parquet",
            )
            with self.assertRaises(ValueError):
                ingest.main(["--datasets", "devign", "--skip-download"], repo_root=repo_root)

            # Fails loudly when project is missing/null
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "id": 3,
                            "func": "int bad2() { return 1; }",
                            "target": 1,
                            "project": None,
                            "commit_id": "b" * 40,
                        }
                    ]
                ),
                raw_dev / "train.parquet",
            )
            with self.assertRaises(ValueError):
                ingest.main(["--datasets", "devign", "--skip-download"], repo_root=repo_root)
