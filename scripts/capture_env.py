from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any, Optional

DEFAULT_PACKAGES: tuple[str, ...] = (
    "torch",
    "numpy",
    "pandas",
    "scikit-learn",
    "transformers",
    "datasets",
    "huggingface_hub",
    "pyarrow",
    "peft",
    "onnx",
    "onnxruntime",
    "onnxruntime-gpu",
    "captum",
    "pyyaml",
    "pytest",
    "jupyterlab",
    "notebook",
)


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _read_git_head_fallback(repo_root: Path) -> Optional[str]:
    """Read full commit SHA from .git/HEAD, loose refs, or packed-refs."""
    git_dir = repo_root / ".git"
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return None

    head_text = head_file.read_text(encoding="utf-8").strip()
    if not head_text:
        return None

    if head_text.startswith("ref: "):
        ref_rel = head_text[5:].strip()
        ref_file = git_dir / Path(ref_rel)
        if ref_file.is_file():
            sha = ref_file.read_text(encoding="utf-8").strip()
            return sha or None

        packed_refs = git_dir / "packed-refs"
        if packed_refs.is_file():
            for line in packed_refs.read_text(encoding="utf-8").splitlines():
                if not line or line.startswith("#") or line.startswith("^"):
                    continue
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref_rel:
                    return parts[0]
        return None

    return head_text


def get_git_state(repo_root: Path) -> tuple[Optional[str], Optional[bool]]:
    """Return (full_40char_sha, git_dirty); git_dirty is None if only .git/HEAD is readable."""
    git_exe = shutil.which("git")
    if git_exe:
        try:
            rev_proc = subprocess.run(
                [git_exe, "-C", str(repo_root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if rev_proc.returncode == 0 and rev_proc.stdout.strip():
                sha = rev_proc.stdout.strip()
                status_proc = subprocess.run(
                    [git_exe, "-C", str(repo_root), "status", "--porcelain"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                dirty: Optional[bool] = (
                    bool(status_proc.stdout.strip())
                    if status_proc.returncode == 0
                    else None
                )
                return sha, dirty
        except (OSError, subprocess.SubprocessError):
            pass

    return _read_git_head_fallback(repo_root), None


def get_git_commit(repo_root: Path) -> Optional[str]:
    """Return full git commit SHA via git CLI or .git/HEAD fallback."""
    return get_git_state(repo_root)[0]


def get_cpu_model() -> str:
    """Return human-readable CPU model string without external dependencies."""
    if sys.platform == "win32":
        try:
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(value, str) and value.strip():
                    return value.strip()
        except (ImportError, OSError):
            pass

    if sys.platform.startswith("linux"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    name = line.split(":", 1)[1].strip()
                    if name:
                        return name

    return platform.processor().strip() or platform.machine() or "unknown"


def get_ram_total_gb() -> Optional[float]:
    """Return total physical RAM in GiB (rounded to 2 decimals)."""
    if sys.platform == "win32" and hasattr(ctypes, "windll"):
        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullTotalPhys / (1024**3), 2)

    if sys.platform.startswith("linux"):
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return round((int(parts[1]) * 1024) / (1024**3), 2)

    return None


def get_nvidia_smi_gpus() -> Optional[list[dict[str, Any]]]:
    """Query GPU name, driver version, and VRAM MiB from nvidia-smi if available."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return None

    try:
        proc = subprocess.run(
            [
                nvsmi,
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0:
        return None

    gpus: list[dict[str, Any]] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            vram_mib: Optional[int] = int(float(parts[2]))
        except ValueError:
            vram_mib = None
        gpus.append(
            {
                "name": parts[0],
                "driver_version": parts[1],
                "memory_total_mib": vram_mib,
            }
        )
    return gpus


def get_pytorch_info() -> dict[str, Any]:
    """Inspect PyTorch and CUDA availability without crashing if torch is absent or broken."""
    try:
        import torch
    except ModuleNotFoundError:
        return {
            "status": "not_installed",
            "installed": False,
            "error": None,
            "version": None,
            "cuda_built_version": None,
            "cuda_available": False,
            "device_count": 0,
            "devices": [],
        }
    except Exception as exc:
        return {
            "status": "broken",
            "installed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "version": None,
            "cuda_built_version": None,
            "cuda_available": False,
            "device_count": 0,
            "devices": [],
        }

    try:
        cuda_available = bool(torch.cuda.is_available())
        devices: list[dict[str, Any]] = []
        device_count = int(torch.cuda.device_count()) if cuda_available else 0

        for idx in range(device_count):
            props = torch.cuda.get_device_properties(idx)
            total_memory = getattr(props, "total_memory", None)
            vram_mib = round(total_memory / (1024**2)) if total_memory is not None else None
            devices.append(
                {
                    "index": idx,
                    "name": torch.cuda.get_device_name(idx),
                    "vram_total_mib": vram_mib,
                }
            )
    except Exception as exc:
        return {
            "status": "broken",
            "installed": True,
            "error": f"{type(exc).__name__}: {exc}",
            "version": str(getattr(torch, "__version__", "")),
            "cuda_built_version": getattr(getattr(torch, "version", None), "cuda", None),
            "cuda_available": False,
            "device_count": 0,
            "devices": [],
        }

    return {
        "status": "ok",
        "installed": True,
        "error": None,
        "version": str(torch.__version__),
        "cuda_built_version": getattr(torch.version, "cuda", None),
        "cuda_available": cuda_available,
        "device_count": device_count,
        "devices": devices,
    }


def get_package_versions(packages: tuple[str, ...]) -> dict[str, Optional[str]]:
    """Return installed versions for tracked Python distributions."""
    versions: dict[str, Optional[str]] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def collect_env_info(
    repo_root: Optional[Path] = None,
    packages: tuple[str, ...] = DEFAULT_PACKAGES,
) -> dict[str, Any]:
    """Collect a portable, path-free snapshot of hardware and software versions."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    git_commit, git_dirty = get_git_state(root)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "python_version": platform.python_version(),
        "cpu": {
            "model": get_cpu_model(),
            "logical_cores": os.cpu_count(),
        },
        "ram_total_gb": get_ram_total_gb(),
        "pytorch": get_pytorch_info(),
        "nvidia_smi": get_nvidia_smi_gpus(),
        "packages": get_package_versions(packages),
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture environment, GPU/CUDA, and package versions as JSON."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON file path to write the captured environment report.",
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Exit with code 1 if PyTorch CUDA is unavailable.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    env = collect_env_info()
    payload = json.dumps(env, indent=2)
    print(payload)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")

    if args.require_cuda and not env["pytorch"]["cuda_available"]:
        print("ERROR: PyTorch CUDA is not available.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
