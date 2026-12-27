from __future__ import annotations

import builtins
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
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
            "git_dirty",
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
        self.assertNotIn("jupyter", env["packages"])
        for pkg in ("jupyterlab", "notebook", "pyarrow", "huggingface_hub"):
            self.assertIn(pkg, env["packages"])

        serialized = json.dumps(env)
        self.assertNotIn(str(Path.home()), serialized)

    def test_get_git_commit_reads_head_when_git_missing(self) -> None:
        full_sha = "1f328f03327fc1d0c25847a45617ba2d31688fc7"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            refs_dir = root / ".git" / "refs" / "heads"
            refs_dir.mkdir(parents=True)
            (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (refs_dir / "main").write_text(f"{full_sha}\n", encoding="utf-8")

            with patch("scripts.capture_env.shutil.which", return_value=None):
                commit, dirty = capture_env.get_git_state(root)

            self.assertEqual(commit, full_sha)
            self.assertIsNone(dirty)

    def test_get_git_state_reads_packed_refs_when_loose_ref_missing(self) -> None:
        packed_sha = "9d965fd0123456789abcdef0123456789abcdef0"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            git_dir = root / ".git"
            git_dir.mkdir(parents=True)
            (git_dir / "HEAD").write_text("ref: refs/heads/feat/packed\n", encoding="utf-8")
            (git_dir / "packed-refs").write_text(
                "# pack-refs with: peeled fully-peeled sorted\n"
                f"{packed_sha} refs/heads/feat/packed\n"
                "^0000000000000000000000000000000000000000\n",
                encoding="utf-8",
            )

            with patch("scripts.capture_env.shutil.which", return_value=None):
                commit, dirty = capture_env.get_git_state(root)

            self.assertEqual(commit, packed_sha)
            self.assertIsNone(dirty)

    def test_get_git_state_reads_detached_head(self) -> None:
        detached_sha = "a30276e1bbec449c1c932f6a664b4c06942154f1"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            git_dir = root / ".git"
            git_dir.mkdir(parents=True)
            (git_dir / "HEAD").write_text(f"{detached_sha}\n", encoding="utf-8")

            with patch("scripts.capture_env.shutil.which", return_value=None):
                commit, dirty = capture_env.get_git_state(root)

            self.assertEqual(commit, detached_sha)
            self.assertIsNone(dirty)

    def test_get_git_state_uses_git_cli_when_available(self) -> None:
        full_sha = "4d8647a9b52fdd2ae42343c60fd6c7c48bbff25e"

        def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if "rev-parse" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{full_sha}\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout=" M .gitignore\n", stderr="")

        with patch("scripts.capture_env.shutil.which", return_value="git"):
            with patch("scripts.capture_env.subprocess.run", side_effect=_fake_run):
                commit, dirty = capture_env.get_git_state(REPO_ROOT)

        self.assertEqual(commit, full_sha)
        self.assertTrue(dirty)

    def test_get_pytorch_info_handles_missing_and_broken_torch(self) -> None:
        with patch.dict(sys.modules, {"torch": None}):
            missing = capture_env.get_pytorch_info()

        self.assertEqual(missing["status"], "not_installed")
        self.assertFalse(missing["installed"])
        self.assertFalse(missing["cuda_available"])
        self.assertEqual(missing["device_count"], 0)
        self.assertEqual(missing["devices"], [])

        real_import = builtins.__import__

        def _broken_import(name: str, *args: object, **kwargs: object) -> object:
            if name == "torch":
                raise OSError("WinError 126: failed to load CUDA DLL")
            return real_import(name, *args, **kwargs)

        with patch.dict(sys.modules, clear=False):
            sys.modules.pop("torch", None)
            with patch("builtins.__import__", side_effect=_broken_import):
                broken = capture_env.get_pytorch_info()

        self.assertEqual(broken["status"], "broken")
        self.assertFalse(broken["installed"])
        self.assertFalse(broken["cuda_available"])
        self.assertIn("WinError 126", str(broken["error"]))

    def test_main_writes_output_and_checks_require_cuda(self) -> None:
        fake_cpu_env = {
            "timestamp_utc": "2026-01-01T00:00:00+00:00",
            "git_commit": "abc1234000000000000000000000000000000000",
            "git_dirty": False,
            "os": {"system": "Windows", "release": "11", "machine": "AMD64"},
            "python_version": "3.13.0",
            "cpu": {"model": "Test CPU", "logical_cores": 8},
            "ram_total_gb": 16.0,
            "pytorch": {
                "status": "ok",
                "installed": True,
                "error": None,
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
            self.assertEqual(written["git_commit"], fake_cpu_env["git_commit"])
            self.assertFalse(written["git_dirty"])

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
