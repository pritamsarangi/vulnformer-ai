from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "ml" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vulnformer.data import hf_utils


class HfUtilsTests(unittest.TestCase):
    def test_configure_hf_cache_points_inside_raw_dir(self) -> None:
        with TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            cache_root = hf_utils.configure_hf_cache(raw_dir)

            self.assertEqual(cache_root, raw_dir.resolve() / ".hf_cache")
            self.assertTrue((cache_root / "hub").is_dir())
            self.assertTrue((cache_root / "datasets").is_dir())

    def test_pick_non_test_parquet_skips_test_and_prefers_validation(self) -> None:
        files = [
            "README.md",
            "data/test-00000-of-00001.parquet",
            "data/train-00000-of-00001.parquet",
            "data/validation-00000-of-00001.parquet",
        ]
        self.assertEqual(
            hf_utils.pick_non_test_parquet(files),
            "data/validation-00000-of-00001.parquet",
        )

        with self.assertRaises(FileNotFoundError):
            hf_utils.pick_non_test_parquet(["data/test.parquet", "README.md"])

    def test_fetch_dataset_file_pins_revision_sha_into_raw_dir(self) -> None:
        with TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            expected_sha = "deadbeef1234567890"
            captured: dict[str, object] = {}

            class FakeApi:
                def dataset_info(self, repo_id: str, files_metadata: bool = False):
                    captured["info_repo"] = repo_id
                    return SimpleNamespace(
                        sha=expected_sha,
                        siblings=[
                            SimpleNamespace(rfilename="data/test.parquet"),
                            SimpleNamespace(rfilename="data/validation.parquet"),
                        ],
                    )

            def fake_hf_hub_download(**kwargs):
                captured["download_kwargs"] = kwargs
                out = Path(kwargs["local_dir"]) / kwargs["filename"]
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"parquet-bytes")
                return str(out)

            fake_hf_hub = SimpleNamespace(
                HfApi=FakeApi,
                hf_hub_download=fake_hf_hub_download,
            )

            with patch.dict(sys.modules, {"huggingface_hub": fake_hf_hub}):
                result = hf_utils.fetch_dataset_file(
                    repo_id="org/repo",
                    raw_dir=raw_dir,
                    dataset_subdir="smoke",
                )

            self.assertEqual(result["revision_sha"], expected_sha)
            self.assertEqual(result["filename"], "data/validation.parquet")
            self.assertEqual(captured["download_kwargs"]["revision"], expected_sha)
            self.assertEqual(
                captured["download_kwargs"]["local_dir"],
                raw_dir.resolve() / "smoke",
            )
            self.assertEqual(hf_utils.compute_dir_size_bytes(raw_dir), len(b"parquet-bytes"))


if __name__ == "__main__":
    unittest.main()