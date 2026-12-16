from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import capture_env


class CaptureEnvTests(unittest.TestCase):
    def test_collect_env_info_schema_and_no_home_path(self) -> None:
        env = capture_env.collect_env_info(repo_root=REPO_ROOT)
        expected_keys = {
            "timestamp_utc",
            "git_commit",
            "os",
            "python_version",
            "cpu",
            "ram_total_gb",
            "pytorch",
            "nvidia_smi",
            "packages",
        }
        self.assertEqual(set(env.keys()), expected_keys)
        self.assertIsInstance(env["os"], dict)
        self.assertIsInstance(env["pytorch"], dict)
        self.assertIsInstance(env["packages"], dict)

        serialized = json.dumps(env)
        self.assertNotIn(str(Path.home()), serialized)

    def test_get_git_commit_reads_head_when_git_missing(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            refs_dir = root / ".git" / "refs" / "heads"
            refs_dir.mkdir(parents=True)
            (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (refs_dir / "main").write_text(
                "1f328f03327fc1d0c25847a45617ba2d31688fc7\n",
                encoding="utf-8",
            )

            with patch("scripts.capture_env.shutil.which", return_value=None):
                commit = capture_env.get_git_commit(root)

            self.assertEqual(commit, "1f328f0")

    def test_get_pytorch_info_handles_missing_torch(self) -> None:
        with patch.dict(sys.modules, {"torch": None}):
            info = capture_env.get_pytorch_info()

        self.assertFalse(info["installed"])
        self.assertFalse(info["cuda_available"])
        self.assertEqual(info["device_count"], 0)
        self.assertEqual(info["devices"], [])

    def test_main_writes_output_and_checks_require_cuda(self) -> None:
        fake_cpu_env = {
            "timestamp_utc": "2026-01-01T00:00:00+00:00",
            "git_commit": "abc1234",
            "os": {"system": "Windows", "release": "11", "machine": "AMD64"},
            "python_version": "3.13.0",
            "cpu": {"model": "Test CPU", "logical_cores": 8},
            "ram_total_gb": 16.0,
            "pytorch": {
                "installed": True,
                "version": "2.0.0",
                "cuda_built_version": None,
                "cuda_available": False,
                "device_count": 0,
                "devices": [],
            },
            "nvidia_smi": None,
            "packages": {"torch": "2.0.0"},
        }
        fake_gpu_env = {
            **fake_cpu_env,
            "pytorch": {
                **fake_cpu_env["pytorch"],
                "cuda_built_version": "13.0",
                "cuda_available": True,
                "device_count": 1,
                "devices": [{"index": 0, "name": "Mock GPU", "vram_total_mib": 4096}],
            },
        }

        with TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "nested" / "env.json"
            stdout_buf = io.StringIO()
            with patch("scripts.capture_env.collect_env_info", return_value=fake_cpu_env):
                with redirect_stdout(stdout_buf):
                    rc_ok = capture_env.main(["--output", str(out_path)])

            self.assertEqual(rc_ok, 0)
            self.assertTrue(out_path.is_file())
            written = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(written["git_commit"], "abc1234")

            stderr_buf = io.StringIO()
            with patch("scripts.capture_env.collect_env_info", return_value=fake_cpu_env):
                with redirect_stdout(io.StringIO()), redirect_stderr(stderr_buf):
                    rc_fail = capture_env.main(["--require-cuda"])

            self.assertEqual(rc_fail, 1)
            self.assertIn("CUDA is not available", stderr_buf.getvalue())

            gpu_stderr = io.StringIO()
            with patch("scripts.capture_env.collect_env_info", return_value=fake_gpu_env):
                with redirect_stdout(io.StringIO()), redirect_stderr(gpu_stderr):
                    rc_gpu = capture_env.main(["--require-cuda"])

            self.assertEqual(rc_gpu, 0)
            self.assertEqual(gpu_stderr.getvalue(), "")


if __name__ == "__main__":
    unittest.main()