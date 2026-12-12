"""Load the reference kernel and, when a toolchain exists, native ones.

Compilation and CPU-feature failures are stored on the backend record.
They are not raised from :meth:`KernelLoader.probe`.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ultra_manager.oku_kernels.reference.mix import forward as reference_forward
from ultra_manager.oku_kernels.reference.mix import reverse as reference_reverse


class BackendUnavailable(RuntimeError):
    """The named backend cannot be called in this process."""


@dataclass(frozen=True)
class BackendStatus:
    name: str
    available: bool
    reason: str | None
    source: str | None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "available": self.available,
            "reason": self.reason,
            "source": self.source,
        }


class NativeKernel:
    def __init__(self, dll_path: Path) -> None:
        self.dll_path = dll_path
        self._dll = ctypes.CDLL(str(dll_path))
        pointer = ctypes.POINTER(ctypes.c_uint64)
        for name in ("oku_forward", "oku_reverse"):
            fn = getattr(self._dll, name)
            fn.argtypes = [pointer, pointer, ctypes.c_uint64]
            fn.restype = None
        self._forward = self._dll.oku_forward
        self._reverse = self._dll.oku_reverse

    def forward(self, a: np.ndarray, b: np.ndarray) -> None:
        self._call(self._forward, a, b)

    def reverse(self, a: np.ndarray, b: np.ndarray) -> None:
        self._call(self._reverse, a, b)

    def _call(self, fn, a: np.ndarray, b: np.ndarray) -> None:
        fn(
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.c_uint64(int(a.shape[0])),
        )


class ReferenceKernel:
    def forward(self, a: np.ndarray, b: np.ndarray) -> None:
        reference_forward(a, b)

    def reverse(self, a: np.ndarray, b: np.ndarray) -> None:
        reference_reverse(a, b)


def avx2_supported() -> bool:
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
    except (AttributeError, OSError):
        return False


_CACHE: dict[str, tuple[BackendStatus, object | None]] = {}


def _root() -> Path:
    return Path(__file__).resolve().parent


def _run(command: list[str], *, cwd: Path, env: dict[str, str], timeout: float = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _msvc() -> tuple[Path, Path, Path] | None:
    editions = ("Community", "Professional", "Enterprise", "BuildTools")
    program = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    for edition in editions:
        base = program / "Microsoft Visual Studio" / "2022" / edition / "VC" / "Tools" / "MSVC"
        if not base.is_dir():
            continue
        versions = sorted((path for path in base.iterdir() if path.is_dir()), reverse=True)
        for version in versions:
            bindir = version / "bin" / "Hostx64" / "x64"
            cl = bindir / "cl.exe"
            ml64 = bindir / "ml64.exe"
            link = bindir / "link.exe"
            if cl.is_file() and ml64.is_file() and link.is_file():
                return cl, ml64, version
    return None


def _sdk() -> tuple[Path, str] | None:
    program_x86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    root = program_x86 / "Windows Kits" / "10"
    include = root / "Include"
    lib = root / "Lib"
    if not include.is_dir() or not lib.is_dir():
        return None
    versions = sorted((path.name for path in include.iterdir() if path.is_dir()), reverse=True)
    for version in versions:
        ucrt = lib / version / "ucrt" / "x64"
        um = lib / version / "um" / "x64"
        if (include / version / "ucrt").is_dir() and (um / "kernel32.lib").is_file() and ucrt.is_dir():
            return root, version
    return None


def _msvc_env(msvc_root: Path, sdk_root: Path, sdk_version: str) -> dict[str, str]:
    include = [
        str(msvc_root / "include"),
        str(sdk_root / "Include" / sdk_version / "ucrt"),
        str(sdk_root / "Include" / sdk_version / "shared"),
        str(sdk_root / "Include" / sdk_version / "um"),
    ]
    lib = [
        str(msvc_root / "lib" / "x64"),
        str(sdk_root / "Lib" / sdk_version / "ucrt" / "x64"),
        str(sdk_root / "Lib" / sdk_version / "um" / "x64"),
    ]
    env = os.environ.copy()
    bindir = str(msvc_root / "bin" / "Hostx64" / "x64")
    env["INCLUDE"] = ";".join(include)
    env["LIB"] = ";".join(lib)
    env["PATH"] = bindir + os.pathsep + env.get("PATH", "")
    return env


def _smoke(dll_path: Path) -> tuple[bool, str]:
    script = (
        "import ctypes, sys\n"
        "dll = ctypes.CDLL(sys.argv[1])\n"
        "ptr = ctypes.POINTER(ctypes.c_uint64)\n"
        "for name in ('oku_forward', 'oku_reverse'):\n"
        "    fn = getattr(dll, name)\n"
        "    fn.argtypes = [ptr, ptr, ctypes.c_uint64]\n"
        "    fn.restype = None\n"
        "a = (ctypes.c_uint64 * 4)(1, 2, 3, 4)\n"
        "b = (ctypes.c_uint64 * 4)(5, 6, 7, 8)\n"
        "dll.oku_forward(a, b, 4)\n"
        "dll.oku_reverse(a, b, 4)\n"
        "assert list(a) == [1, 2, 3, 4] and list(b) == [5, 6, 7, 8]\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script, str(dll_path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        return False, tail[-800:]
    return True, ""


class KernelLoader:
    def __init__(self) -> None:
        self._status: dict[str, BackendStatus] = {}
        self._kernels: dict[str, object] = {"reference": ReferenceKernel()}
        self._status["reference"] = BackendStatus("reference", True, None, "numpy")

    def status(self) -> dict[str, dict]:
        self.probe()
        return {name: item.to_dict() for name, item in self._status.items()}

    def probe(self) -> dict[str, BackendStatus]:
        if "cpp" not in self._status:
            self._status["cpp"] = self._try_native("cpp", _root() / "cpp" / "reversible_mix.cpp", avx=False)
        if "avx2" not in self._status:
            if not avx2_supported() and sys.platform == "win32":
                self._status["avx2"] = BackendStatus("avx2", False, "AVX2 is not reported by the OS", None)
            elif sys.platform != "win32" and not avx2_supported():
                self._status["avx2"] = self._try_native("avx2", _root() / "simd" / "reversible_mix_avx2.cpp", avx=True)
            else:
                self._status["avx2"] = self._try_native("avx2", _root() / "simd" / "reversible_mix_avx2.cpp", avx=True)
        if "asm" not in self._status:
            self._status["asm"] = self._try_asm()
        return dict(self._status)

    def get(self, name: str):
        self.probe()
        status = self._status.get(name)
        if status is None or not status.available:
            reason = None if status is None else status.reason
            raise BackendUnavailable(reason or f"backend {name} is unavailable")
        return self._kernels[name]

    def _try_native(self, name: str, source: Path, *, avx: bool) -> BackendStatus:
        cached = _CACHE.get(name)
        if cached is not None:
            status, kernel = cached
            if kernel is not None:
                self._kernels[name] = kernel
            return status
        if not source.is_file():
            return BackendStatus(name, False, f"source missing: {source.name}", None)
        compiler = shutil.which("g++") or shutil.which("clang++")
        try:
            if compiler and sys.platform != "win32":
                dll = self._compile_unix(name, source, compiler, avx=avx)
            elif sys.platform == "win32":
                dll = self._compile_msvc(name, source, avx=avx)
            elif compiler:
                dll = self._compile_unix(name, source, compiler, avx=avx)
            else:
                status = BackendStatus(name, False, "no C++ compiler found", str(source))
                _CACHE[name] = (status, None)
                return status
        except BackendUnavailable as exc:
            status = BackendStatus(name, False, str(exc), str(source))
            _CACHE[name] = (status, None)
            return status
        except (OSError, subprocess.TimeoutExpired) as exc:
            status = BackendStatus(name, False, str(exc), str(source))
            _CACHE[name] = (status, None)
            return status
        ok, detail = _smoke(dll)
        if not ok:
            status = BackendStatus(name, False, f"native smoke test failed: {detail}", str(source))
            _CACHE[name] = (status, None)
            return status
        kernel = NativeKernel(dll)
        self._kernels[name] = kernel
        status = BackendStatus(name, True, None, str(source))
        _CACHE[name] = (status, kernel)
        return status

    def _compile_msvc(self, name: str, source: Path, *, avx: bool) -> Path:
        found = _msvc()
        sdk = _sdk()
        if found is None or sdk is None:
            raise BackendUnavailable("MSVC or the Windows SDK was not found")
        _cl, _ml64, msvc_root = found
        sdk_root, sdk_version = sdk
        env = _msvc_env(msvc_root, sdk_root, sdk_version)
        work = _workdir(name, source)
        dll = work / f"{name}.dll"
        if dll.is_file():
            return dll
        command = [
            str(_cl),
            "/nologo",
            "/O2",
            "/LD",
            "/EHsc",
            f"/Fo{work / (name + '.obj')}",
            f"/Fe{dll}",
            str(source),
        ]
        if avx:
            command.insert(3, "/arch:AVX2")
        proc = _run(command, cwd=work, env=env)
        if proc.returncode != 0 or not dll.is_file():
            detail = (proc.stderr or proc.stdout or "cl failed").strip()
            raise BackendUnavailable(detail[-800:])
        return dll

    def _compile_unix(self, name: str, source: Path, compiler: str, *, avx: bool) -> Path:
        work = _workdir(name, source)
        dll = work / f"lib{name}.so"
        if dll.is_file():
            return dll
        command = [compiler, "-O2", "-shared", "-fPIC", "-o", str(dll), str(source)]
        if avx:
            command[1:1] = ["-mavx2"]
        proc = _run(command, cwd=work, env=os.environ.copy())
        if proc.returncode != 0 or not dll.is_file():
            detail = (proc.stderr or proc.stdout or "compiler failed").strip()
            raise BackendUnavailable(detail[-800:])
        return dll

    def _try_asm(self) -> BackendStatus:
        cached = _CACHE.get("asm")
        if cached is not None:
            status, kernel = cached
            if kernel is not None:
                self._kernels["asm"] = kernel
            return status
        source = _root() / "asm" / "reversible_mix.asm"
        if not source.is_file():
            return BackendStatus("asm", False, "assembly source is missing", None)
        if sys.platform != "win32":
            return BackendStatus("asm", False, "the shipped assembly is Windows x64 MASM", str(source))
        found = _msvc()
        sdk = _sdk()
        if found is None or sdk is None:
            return BackendStatus("asm", False, "ml64 or the Windows SDK was not found", str(source))
        cl, ml64, msvc_root = found
        del cl
        try:
            dll = self._assemble(ml64, msvc_root, sdk[0], sdk[1], source)
        except BackendUnavailable as exc:
            status = BackendStatus("asm", False, str(exc), str(source))
            _CACHE["asm"] = (status, None)
            return status
        except (OSError, subprocess.TimeoutExpired) as exc:
            status = BackendStatus("asm", False, str(exc), str(source))
            _CACHE["asm"] = (status, None)
            return status
        ok, detail = _smoke(dll)
        if not ok:
            status = BackendStatus("asm", False, f"assembly smoke test failed: {detail}", str(source))
            _CACHE["asm"] = (status, None)
            return status
        kernel = NativeKernel(dll)
        self._kernels["asm"] = kernel
        status = BackendStatus("asm", True, None, str(source))
        _CACHE["asm"] = (status, kernel)
        return status

    def _assemble(self, ml64: Path, msvc_root: Path, sdk_root: Path, sdk_version: str, source: Path) -> Path:
        env = _msvc_env(msvc_root, sdk_root, sdk_version)
        work = _workdir("asm", source)
        obj = work / "reversible_mix.obj"
        dll = work / "asm.dll"
        if dll.is_file():
            return dll
        assembled = _run(
            [str(ml64), "/nologo", "/c", f"/Fo{obj}", str(source)],
            cwd=work,
            env=env,
        )
        if assembled.returncode != 0 or not obj.is_file():
            detail = (assembled.stderr or assembled.stdout or "ml64 failed").strip()
            raise BackendUnavailable(detail[-800:])
        link = msvc_root / "bin" / "Hostx64" / "x64" / "link.exe"
        linked = _run(
            [
                str(link),
                "/nologo",
                "/DLL",
                "/NOENTRY",
                "/NODEFAULTLIB",
                f"/OUT:{dll}",
                f"/EXPORT:oku_forward",
                "/EXPORT:oku_reverse",
                str(obj),
            ],
            cwd=work,
            env=env,
        )
        if linked.returncode != 0 or not dll.is_file():
            detail = (linked.stderr or linked.stdout or "link failed").strip()
            raise BackendUnavailable(detail[-800:])
        return dll


def _workdir(name: str, source: Path) -> Path:
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    path = Path(tempfile.gettempdir()) / "ultra_manager_kernels" / f"{name}-{digest}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def platform_label() -> str:
    return platform.platform()
