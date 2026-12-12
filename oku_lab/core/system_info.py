"""Host inventory for an experiment record.

GPU fields here are detection of hardware. Phase 1 does not run the
reservoir on a GPU, and ``gpu.compute_used`` is false for that reason.
"""

from __future__ import annotations

import hashlib
import os
import platform
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import psutil

from oku_lab import __version__


_PROJECT_TABLE = re.compile(r"(?m)^\[project\][ \t]*\r?\n(.*?)(?=^\[|\Z)", re.S)
_VERSION_LINE = re.compile(r'(?m)^version[ \t]*=[ \t]*"([^"]+)"[ \t]*$')

_BLAS_ENV = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_project_version(pyproject: Path) -> str | None:
    """Read ``[project].version`` without requiring Python 3.11's tomllib."""
    text = pyproject.read_text(encoding="utf-8")
    table = _PROJECT_TABLE.search(text)
    if table is None:
        return None
    found = _VERSION_LINE.search(table.group(1))
    if found is None:
        return None
    return found.group(1)


def _creationflags() -> int:
    if sys.platform == "win32":
        return subprocess.CREATE_NO_WINDOW
    return 0


def _capture(args: list[str], *, cwd: Path | None, timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=_creationflags(),
    )


def _cpu_model() -> str | None:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                value, _kind = winreg.QueryValueEx(key, "ProcessorNameString")
            text = str(value).strip()
            if text:
                return text
        except OSError:
            pass
    if sys.platform.startswith("linux"):
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        except OSError:
            cpuinfo = ""
        for line in cpuinfo.splitlines():
            if line.lower().startswith("model name"):
                text = line.split(":", 1)[1].strip()
                if text:
                    return text
    processor = platform.processor().strip()
    return processor or None


_MAX_CHANGED_FILES = 200
_MAX_DIFF_BYTES = 8 * 1024 * 1024


def _parse_porcelain(text: str) -> list[dict]:
    """Paths and status codes only. File contents are not read."""
    files = []
    for line in text.splitlines():
        if len(line) < 4:
            continue
        files.append({"status": line[:2], "path": line[3:]})
    return files


def _empty_diff(reason: str) -> dict:
    return {
        "sha256": None,
        "bytes_hashed": 0,
        "omitted_reason": reason,
        "note": "Diff text is not stored.",
    }


def _hash_git_diff(root: Path) -> dict:
    """Hash ``git diff HEAD`` without keeping the diff text.

    Untracked file contents are not read. A diff larger than the cap is
    not hashed and is not stored.
    """
    try:
        proc = subprocess.Popen(
            ["git", "diff", "HEAD"],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_creationflags(),
        )
    except OSError as exc:
        return _empty_diff(str(exc))
    stderr_parts: list[bytes] = []

    def _drain() -> None:
        if proc.stderr is not None:
            stderr_parts.append(proc.stderr.read())

    drainer = threading.Thread(target=_drain, daemon=True)
    drainer.start()
    hasher = hashlib.sha256()
    total = 0
    omitted = None
    assert proc.stdout is not None
    try:
        while True:
            chunk = proc.stdout.read(65536)
            if not chunk:
                break
            if total + len(chunk) > _MAX_DIFF_BYTES:
                omitted = (
                    f"diff exceeds {_MAX_DIFF_BYTES} bytes; "
                    "hash omitted and diff text was not stored"
                )
                proc.kill()
                break
            hasher.update(chunk)
            total += len(chunk)
        returncode = proc.wait(timeout=30)
    except Exception as exc:
        proc.kill()
        drainer.join(timeout=2)
        return _empty_diff(str(exc))
    drainer.join(timeout=2)
    if omitted:
        return {
            "sha256": None,
            "bytes_hashed": total,
            "omitted_reason": omitted,
            "note": "Diff text is not stored.",
        }
    if returncode != 0:
        message = b"".join(stderr_parts).decode("utf-8", "replace").strip()
        return _empty_diff(message or f"git diff exited {returncode}")
    return {
        "sha256": hasher.hexdigest(),
        "bytes_hashed": total,
        "omitted_reason": None,
        "note": (
            "sha256 of git diff HEAD. Diff text is not stored. "
            "Untracked file contents are not read."
        ),
    }


def _git_unavailable(reason: str) -> dict:
    return {
        "commit": None,
        "dirty": None,
        "error": reason,
        "changed_files": [],
        "changed_file_count": 0,
        "changed_files_truncated": False,
        "diff": _empty_diff(reason),
    }


def _git_info(root: Path) -> dict:
    try:
        head = _capture(["git", "rev-parse", "HEAD"], cwd=root, timeout=5)
        dirty = _capture(["git", "status", "--porcelain"], cwd=root, timeout=5)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _git_unavailable(str(exc))
    if head.returncode != 0:
        return _git_unavailable(head.stderr.strip() or f"git rev-parse exited {head.returncode}")
    commit = head.stdout.strip() or None
    if dirty.returncode != 0:
        info = _git_unavailable(dirty.stderr.strip() or f"git status exited {dirty.returncode}")
        info["commit"] = commit
        info["diff"] = _hash_git_diff(root)
        return info
    parsed = _parse_porcelain(dirty.stdout)
    truncated = len(parsed) > _MAX_CHANGED_FILES
    return {
        "commit": commit,
        "dirty": bool(parsed),
        "error": None,
        "changed_files": parsed[:_MAX_CHANGED_FILES],
        "changed_file_count": len(parsed),
        "changed_files_truncated": truncated,
        "diff": _hash_git_diff(root),
    }


def _parse_mib(text: str) -> int | None:
    try:
        return int(float(text))
    except ValueError:
        return None


def _probe_gpu() -> dict:
    """Record NVIDIA device identity when ``nvidia-smi`` answers.

    ``compute_used`` stays false. Detection is not a GPU benchmark.
    """
    note = "Detection only. Phase 1 collects no GPU timing."
    try:
        proc = _capture(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            cwd=None,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "detected": False,
            "compute_used": False,
            "name": None,
            "memory_total_mib": None,
            "driver_version": None,
            "devices": [],
            "error": str(exc),
            "note": note,
        }
    if proc.returncode != 0:
        return {
            "detected": False,
            "compute_used": False,
            "name": None,
            "memory_total_mib": None,
            "driver_version": None,
            "devices": [],
            "error": proc.stderr.strip() or f"nvidia-smi exited {proc.returncode}",
            "note": note,
        }
    devices = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        devices.append(
            {
                "name": parts[0] if len(parts) > 0 and parts[0] else None,
                "memory_total_mib": _parse_mib(parts[1]) if len(parts) > 1 else None,
                "driver_version": parts[2] if len(parts) > 2 and parts[2] else None,
            }
        )
    first = devices[0] if devices else {}
    return {
        "detected": bool(devices),
        "compute_used": False,
        "name": first.get("name"),
        "memory_total_mib": first.get("memory_total_mib"),
        "driver_version": first.get("driver_version"),
        "devices": devices,
        "error": None if devices else "nvidia-smi returned no devices",
        "note": note,
    }


def collect_system_info(root: Path | None = None) -> dict:
    """Collect the host facts stored with every experiment."""
    root = repo_root() if root is None else Path(root)
    pyproject = root / "pyproject.toml"
    version = None
    version_error = None
    try:
        version = read_project_version(pyproject)
        if version is None:
            version_error = "project version not found"
    except OSError as exc:
        version_error = str(exc)
    memory = psutil.virtual_memory()
    cpu_model = _cpu_model()
    cpu_physical = psutil.cpu_count(logical=False)
    cpu_logical = psutil.cpu_count(logical=True)
    return {
        "oku_version": __version__,
        "repository_version": version,
        "repository_version_error": version_error,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy_version": np.__version__,
        "psutil_version": psutil.__version__,
        "operating_system": platform.platform(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
        },
        "python": {
            "version": platform.python_version(),
            "version_string": " ".join(sys.version.split()),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "prefix": sys.prefix,
        },
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_physical": cpu_physical,
        "cpu_logical": cpu_logical,
        "cpu": {
            "model": cpu_model,
            "physical": cpu_physical,
            "logical": cpu_logical,
        },
        "ram_total_bytes": int(memory.total),
        "blas_thread_env": {name: os.environ.get(name) for name in _BLAS_ENV},
        "git": _git_info(root),
        "gpu": _probe_gpu(),
        "notes": (
            "Host inventory collected at the start of the experiment. "
            "gpu.compute_used is false: the reservoir runs under NumPy."
        ),
    }
