from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import unittest

import pyarrow.parquet as pq

from vulnformer.data.common import (
    COMMON_SCHEMA,
    DEFAULT_DATASETS,
    SPLITS,
    hash_normalized_code,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "ml" / "data" / "processed"
CLEAN_DIR = REPO_ROOT / "ml" / "data" / "clean"

PROCESSED_PRESENT = (PROCESSED_DIR / "ingestion_manifest.json").is_file() and all(
    (PROCESSED_DIR / f"{name}.parquet").is_file() for name in DEFAULT_DATASETS
)
CLEAN_PRESENT = (CLEAN_DIR / "cleaning_manifest.json").is_file() and all(
    (CLEAN_DIR / f).is_file()
    for f in (
        "primevul_train_clean.parquet",
        "bigvul_clean.parquet",
        "primevul_validation.parquet",
        "primevul_test.parquet",
        "devign_eval.parquet",
    )
)


@unittest.skipUnless(PROCESSED_PRESENT, "Real processed datasets not present on disk.")
class ProcessedDataContractTests(unittest.TestCase):
    def test_processed_parquets_match_schema_manifest_and_non_empty_keys(self) -> None:
        manifest = json.loads(
            (PROCESSED_DIR / "ingestion_manifest.json").read_text(encoding="utf-8")
        )
        for ds_name in DEFAULT_DATASETS:
            entry = manifest["datasets"][ds_name]
            self.assertTrue(entry.get("revision_sha"))

            pf = pq.ParquetFile(PROCESSED_DIR / f"{ds_name}.parquet")
            self.assertEqual(pf.schema_arrow, COMMON_SCHEMA)
            self.assertEqual(pf.metadata.num_rows, entry["stats"]["total_rows"])

            for batch in pf.iter_batches(
                batch_size=25_000,
                columns=["source_split", "project", "commit", "label"],
            ):
                data = batch.to_pydict()
                for sp, proj, commit, lbl in zip(
                    data["source_split"], data["project"], data["commit"], data["label"]
                ):
                    self.assertIn(sp, SPLITS)
                    self.assertTrue(str(proj).strip())
                    self.assertTrue(str(commit).strip())
                    self.assertIn(int(lbl), (0, 1))


@unittest.skipUnless(CLEAN_PRESENT, "Cleaned datasets not generated yet under ml/data/clean/.")
class CleanDataContractTests(unittest.TestCase):
    def test_clean_outputs_have_zero_eval_leakage_zero_conflicts_and_untouched_primevul_eval(
        self,
    ) -> None:
        manifest = json.loads(
            (CLEAN_DIR / "cleaning_manifest.json").read_text(encoding="utf-8")
        )

        eval_hashes: set[str] = set()
        eval_commits: set[str] = set()
        for fname in ("primevul_validation.parquet", "primevul_test.parquet", "devign_eval.parquet"):
            pf = pq.ParquetFile(CLEAN_DIR / fname)
            self.assertEqual(pf.schema_arrow, COMMON_SCHEMA)
            for batch in pf.iter_batches(
                batch_size=25_000, columns=["function_code", "commit"]
            ):
                data = batch.to_pydict()
                for code, cm in zip(data["function_code"], data["commit"]):
                    h = hash_normalized_code(code)
                    if h is not None:
                        eval_hashes.add(h)
                    eval_commits.add(str(cm))

        # PrimeVul official validation/test counts must remain exact matches to processed PrimeVul.
        raw_pv_pf = pq.ParquetFile(PROCESSED_DIR / "primevul.parquet")
        raw_val_rows = 0
        raw_test_rows = 0
        for batch in raw_pv_pf.iter_batches(batch_size=25_000, columns=["source_split"]):
            for sp in batch.to_pydict()["source_split"]:
                if sp == "validation":
                    raw_val_rows += 1
                elif sp == "test":
                    raw_test_rows += 1
        self.assertEqual(manifest["eval_outputs"]["primevul_validation"]["rows"], raw_val_rows)
        self.assertEqual(manifest["eval_outputs"]["primevul_test"]["rows"], raw_test_rows)

        for train_file in ("primevul_train_clean.parquet", "bigvul_clean.parquet"):
            pf = pq.ParquetFile(CLEAN_DIR / train_file)
            self.assertEqual(pf.schema_arrow, COMMON_SCHEMA)
            masks: dict[str, int] = defaultdict(int)
            for batch in pf.iter_batches(
                batch_size=25_000, columns=["function_code", "commit", "label"]
            ):
                data = batch.to_pydict()
                for code, cm, lbl in zip(
                    data["function_code"], data["commit"], data["label"]
                ):
                    h = hash_normalized_code(code)
                    self.assertIsNotNone(h)
                    self.assertNotIn(h, eval_hashes)
                    self.assertNotIn(str(cm), eval_commits)
                    masks[h] |= 2 if int(lbl) == 1 else 1
            self.assertFalse(any(m == 3 for m in masks.values()))
