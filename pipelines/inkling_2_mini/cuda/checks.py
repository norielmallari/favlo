"""Compile the CUDA step."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from favlo.host import cuda_home

_HERE = Path(__file__).resolve().parent
_ENGINE = _HERE / "engine.cu"
_KERNELS = _HERE / "kernels.cu"
_DLL = _HERE / "engine.dll" if os.name == "nt" else _HERE / "build" / "libengine.so"
_GENCODE = ("arch=compute_86,code=sm_86",)


def shipped_engine() -> Path:
    """Compile the step when its source is newer than the library."""
    home = cuda_home()
    if home is None:
        message = "CUDA Toolkit is not installed"
        raise RuntimeError(message)
    return _compile(home, (_ENGINE, _KERNELS), _DLL)


def _nvcc(home: Path) -> Path:
    for name in ("nvcc.exe", "nvcc"):
        candidate = home / "bin" / name
        if candidate.is_file():
            return candidate
    message = f"nvcc is missing under {home}"
    raise RuntimeError(message)


def _msvc() -> Path | None:
    if os.name != "nt":
        return None
    roots = (
        Path(r"C:\Program Files\Microsoft Visual Studio"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
    )
    compilers = [
        path
        for root in roots
        if root.is_dir()
        for path in root.glob(r"*\*\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe")
    ]
    if not compilers:
        return None
    return sorted(compilers)[-1].parent


def _compile(home: Path, sources: tuple[Path, ...], output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file() and all(output.stat().st_mtime >= source.stat().st_mtime for source in sources):
        return output
    command = [
        str(_nvcc(home)),
        "-shared",
        "-O2",
        "-std=c++17",
        *[f"-gencode={item}" for item in _GENCODE],
        *[str(source) for source in sources],
        "-o",
        str(output),
        "-lcublas",
    ]
    msvc = _msvc()
    if msvc is not None:
        command[1:1] = ["-allow-unsupported-compiler", f"-ccbin={msvc}"]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip() or "nvcc failed"
        raise RuntimeError(detail)
    return output
