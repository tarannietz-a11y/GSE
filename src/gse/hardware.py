"""Hardware and runtime capability detection."""
from __future__ import annotations
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

def _read_meminfo_bytes() -> int | None:
    path = Path("/proc/meminfo")
    if not path.exists():
        return None
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None

def _gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "nvidia_smi": shutil.which("nvidia-smi"), "nvidia": [],
        "pytorch_available": importlib.util.find_spec("torch") is not None,
        "cuda_available": False, "cuda_version": None, "pytorch_version": None,
    }
    if info["nvidia_smi"]:
        try:
            p = subprocess.run(
                [info["nvidia_smi"], "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if p.returncode == 0:
                info["nvidia"] = [x.strip() for x in p.stdout.splitlines() if x.strip()]
        except (OSError, subprocess.TimeoutExpired):
            pass
    if info["pytorch_available"]:
        try:
            import torch
            info["pytorch_version"] = torch.__version__
            info["cuda_available"] = bool(torch.cuda.is_available())
            info["cuda_version"] = torch.version.cuda
            if info["cuda_available"]:
                info["cuda_devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        except Exception as exc:
            info["pytorch_error"] = f"{type(exc).__name__}: {exc}"
    return info

def collect_diagnostics() -> dict[str, Any]:
    memory = _read_meminfo_bytes()
    if memory is None:
        try:
            import psutil
            memory = int(psutil.virtual_memory().total)
        except Exception:
            pass
    from gse import __version__
    return {
        "gse_version": __version__, "python": sys.version.split()[0],
        "platform": platform.platform(), "system": platform.system(),
        "machine": platform.machine(), "cpu": platform.processor() or platform.machine() or "Unknown",
        "cpu_logical_cores": os.cpu_count(), "memory_total_bytes": memory,
        "gpu": _gpu_info(),
        "display": {
            "display_env": os.environ.get("DISPLAY"),
            "wayland_display": os.environ.get("WAYLAND_DISPLAY"),
            "xvfb_run": shutil.which("xvfb-run"),
        },
    }
