from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from vulnformer.data import clean
from vulnformer.data.commits import (
    CommitNormalizer,
    finalize_commit_stats,
    new_commit_stats,
    record_commit_result,
)
from vulnformer.data.common import COMMON_SCHEMA


def _write_processed(path: Path, rows: list[dict[str, object]]) -> None:
    payload = [
        {
            "id": str(row.get("id", f"id:{idx}")),
            "source_dataset": str(row["source_dataset"]),
            "source_split": str(row["source_split"]),
            "project": str(row["project"]),
            "commit": str(row["commit"]),
            "language": "c",
            "function_code": str(row["function_code"]),
            "label": int(row["label"]),
            "cve_id": None,
            "date": row.get("date"),
            "cwe_ids": None,
        }
        for idx, row in enumerate(rows)
    ]
    pq.write_table(pa.Table.from_pylist(payload, schema=COMMON_SCHEMA), path)


class CommitAndCleanTests(unittest.TestCase):
    def test_commit_normalization_with_real_messy_patterns(self) -> None:
        full_sha_a = "03628449b75a93787eb2359412a3980365dda49b"
        full_sha_b = "0bfb970f43acd1e81d11be1154805f86655f15d5"
        full_sha_c = "84ac07c111111111111111111111111111111111"
        ambig_sha_1 = "3014e198aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        ambig_sha_2 = "3014e198bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

        samples = [
            ("chrome", f"{full_sha_a}#diff-f8c0128e14031ed9307d47f10f601b54"),
            ("chrome", f"{full_sha_b.upper()}?w=1"),
            ("openssl", full_sha_c),
            ("openssl", "84ac07c"),  # 7-char prefix matching full_sha_c in openssl
            ("linux", "84ac07c"),    # same 7-char prefix in DIFFERENT project -> must NOT match openssl
            ("qemu", ambig_sha_1),
            ("qemu", ambig_sha_2),
            ("qemu", "3014e198"),    # ambiguous 8-char prefix in qemu -> isolated
            ("bigvul_proj", "293d9d"),  # < 7 chars -> never prefix matched
            ("curl", "curl-7_50_2~32"), # tag-style ID -> own group
        ]
        normalizer = CommitNormalizer.from_project_commits(samples)
        stats = new_commit_stats()
        results = []
        for proj, cm in samples:
            res = normalizer.normalize(proj, cm)
            record_commit_result(stats, res)
            results.append(res)

        final = finalize_commit_stats(stats)
        self.assertEqual(results[0].canonical_commit, full_sha_a)
        self.assertEqual(results[0].rule, "resolved_via_strip_or_lowercase")
        self.assertEqual(results[1].canonical_commit, full_sha_b)
        self.assertEqual(results[1].rule, "resolved_via_strip_or_lowercase")
        self.assertEqual(results[3].canonical_commit, full_sha_c)
        self.assertEqual(results[3].rule, "prefix_matched_abbrev")
        self.assertEqual(results[4].rule, "unresolved_abbrev_no_match")
        self.assertNotEqual(results[4].canonical_commit, full_sha_c)
        self.assertEqual(results[7].rule, "unresolved_abbrev_ambiguous")
        self.assertEqual(results[8].rule, "short_lt7_unresolvable")
        self.assertEqual(results[9].rule, "tag_style_unresolvable")

        self.assertEqual(final["total_rows"], 10)
        self.assertEqual(final["stripped_fragment_rows"], 2)
        self.assertEqual(final["lowercased_rows"], 1)
        self.assertEqual(final["rule_counts"]["prefix_matched_abbrev"], 1)
        self.assertEqual(final["rule_counts"]["short_lt7_unresolvable"], 1)
        self.assertEqual(final["rule_counts"]["tag_style_unresolvable"], 1)

    def test_clean_pipeline_enforces_union_conflicts_eval_purges_and_preserves_eval(self) -> None:
        c_eval = "1111111111111111111111111111111111111111"
        c_devign = "2222222222222222222222222222222222222222"
        c_clean_pv = "3333333333333333333333333333333333333333"
        c_clean_bv = "4444444444444444444444444444444444444444"
        c_shared_train = "5555555555555555555555555555555555555555"

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = root / "ml" / "data" / "processed"
            proc.mkdir(parents=True)

            _write_processed(
                proc / "devign.parquet",
                [
                    {
                        "source_dataset": "devign",
                        "source_split": "test",
                        "project": "FFmpeg",
                        "commit": c_devign,
                        "function_code": "void dev_fn() { return; }",
                        "label": 1,
                    },
                    {
                        "source_dataset": "devign",
                        "source_split": "train",
                        "project": "qemu",
                        "commit": "6666666666666666666666666666666666666666",
                        "function_code": "void dev_fn() { return; }",
                        "label": 0,
                    },
                ],
            )
            _write_processed(
                proc / "bigvul.parquet",
                [
                    # Intra-BigVul conflict -> dropped in BOTH bigvul & primevul_train via union
                    {
                        "source_dataset": "bigvul",
                        "source_split": "train",
                        "project": "openssl",
                        "commit": c_shared_train,
                        "function_code": "void conflict_both() { x = 1; }",
                        "label": 0,
                    },
                    {
                        "source_dataset": "bigvul",
                        "source_split": "train",
                        "project": "openssl",
                        "commit": c_shared_train,
                        "function_code": "void conflict_both() { x = 1; }",
                        "label": 1,
                    },
                    # Messy ?w=1 commit matching PrimeVul eval commit -> purged
                    {
                        "source_dataset": "bigvul",
                        "source_split": "validation",
                        "project": "curl",
                        "commit": f"{c_eval}?w=1",
                        "function_code": "void leaked_commit() {}",
                        "label": 0,
                    },
                    # Duplicate clean FFmpeg rows -> collapsed to 1 clean row
                    {
                        "source_dataset": "bigvul",
                        "source_split": "train",
                        "project": "FFmpeg",
                        "commit": c_clean_bv,
                        "function_code": "int safe_bv() { return 0; }",
                        "label": 0,
                    },
                    {
                        "source_dataset": "bigvul",
                        "source_split": "test",
                        "project": "FFmpeg",
                        "commit": c_clean_bv,
                        "function_code": "int\tsafe_bv() { return 0; }",
                        "label": 0,
                    },
                ],
            )
            _write_processed(
                proc / "primevul.parquet",
                [
                    # Also appears in BigVul with {0,1} intra conflict -> union conflict drops from primevul_train too
                    {
                        "source_dataset": "primevul",
                        "source_split": "train",
                        "project": "openssl",
                        "commit": c_shared_train,
                        "function_code": "void conflict_both() { x = 1; }",
                        "label": 1,
                    },
                    # Abbreviated 7-char prefix matching Devign eval commit in same project -> purged
                    {
                        "source_dataset": "primevul",
                        "source_split": "train",
                        "project": "FFmpeg",
                        "commit": c_devign[:7],
                        "function_code": "void abbr_sibling() {}",
                        "label": 0,
                    },
                    # Clean PrimeVul train row
                    {
                        "source_dataset": "primevul",
                        "source_split": "train",
                        "project": "linux",
                        "commit": c_clean_pv,
                        "function_code": "void clean_pv() { free(p); }",
                        "label": 1,
                    },
                    # Untouched PrimeVul validation & test
                    {
                        "source_dataset": "primevul",
                        "source_split": "validation",
                        "project": "curl",
                        "commit": c_eval,
                        "function_code": "void pv_val() {}",
                        "label": 1,
                    },
                    {
                        "source_dataset": "primevul",
                        "source_split": "test",
                        "project": "tar",
                        "commit": "curl-7_50_2~32",
                        "function_code": "void pv_test() {}",
                        "label": 0,
                    },
                ],
            )

            rc = clean.main([], repo_root=root)
            self.assertEqual(rc, 0)
            clean_dir = root / "ml" / "data" / "clean"
            manifest = json.loads((clean_dir / "cleaning_manifest.json").read_text(encoding="utf-8"))

            self.assertEqual(manifest["eval_outputs"]["primevul_validation"]["rows"], 1)
            self.assertEqual(manifest["eval_outputs"]["primevul_test"]["rows"], 1)
            self.assertEqual(manifest["eval_outputs"]["devign_eval"]["rows"], 2)

            pv_train_stats = manifest["training_outputs"]["primevul_train_clean"]
            self.assertEqual(pv_train_stats["kept_rows"], 1)
            self.assertEqual(pv_train_stats["sequential_removed_rows"]["cross_union_conflict"], 1)
            self.assertEqual(
                pv_train_stats["sequential_removed_rows"]["eval_commit_or_project_commit"],
                1,
            )

            bv_stats = manifest["training_outputs"]["bigvul_clean"]
            self.assertEqual(bv_stats["kept_rows"], 1)
            self.assertEqual(bv_stats["sequential_removed_rows"]["intra_conflict"], 2)
            self.assertEqual(
                bv_stats["sequential_removed_rows"]["eval_commit_or_project_commit"],
                1,
            )
            self.assertEqual(bv_stats["sequential_removed_rows"]["within_pool_duplicate"], 1)
            self.assertEqual(
                bv_stats["devign_projects_remaining"]["kept_rows_without_ffmpeg_qemu"],
                0,
            )
