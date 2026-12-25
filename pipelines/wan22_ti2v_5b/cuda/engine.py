"""Load the CUDA step library and compile it when the source is newer."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

from wan22_ti2v_5b.cuda.checks import _compile, _DLL, _ENGINE

_lib: ctypes.CDLL | None = None


class EngineError(RuntimeError):
    pass


def library() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        from favlo.host import cuda_home

        home = cuda_home()
        if home is None:
            message = "CUDA Toolkit is not installed"
            raise EngineError(message)
        dll = _compile(home, _ENGINE, _DLL)
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(home / "bin" / "x64"))
            os.add_dll_directory(str(home / "bin"))
        _lib = ctypes.CDLL(str(dll))
        _bind(_lib)
        if _lib.engine_open() != 0:
            message = "CUDA device open failed"
            raise EngineError(message)
    return _lib


def close() -> None:
    global _lib
    if _lib is not None:
        _lib.engine_close()
        _lib = None


def alloc(nbytes: int) -> int:
    pointer = library().engine_alloc(ctypes.c_size_t(nbytes))
    if not pointer:
        message = f"cudaMalloc failed for {nbytes} bytes"
        raise EngineError(message)
    return int(pointer)


def free(pointer: int) -> None:
    library().engine_free(ctypes.c_void_p(pointer))


def _host(source) -> ctypes.c_void_p:
    if isinstance(source, ctypes.c_void_p):
        return source
    if hasattr(source, "ctypes"):
        return source.ctypes.data_as(ctypes.c_void_p)
    return ctypes.c_void_p(source)


def h2d(destination: int, source, nbytes: int) -> None:
    status = library().engine_h2d(
        ctypes.c_void_p(destination),
        _host(source),
        ctypes.c_size_t(nbytes),
    )
    if status != 0 or library().engine_sync() != 0:
        message = "host to device copy failed"
        raise EngineError(message)


def d2h(destination, source: int, nbytes: int) -> None:
    status = library().engine_d2h(_host(destination), ctypes.c_void_p(source), ctypes.c_size_t(nbytes))
    if status != 0:
        message = "device to host copy failed"
        raise EngineError(message)


def call(name: str, *args: object) -> None:
    status = int(getattr(library(), name)(*args))
    if status != 0:
        message = f"{name} failed with status {status}"
        raise EngineError(message)


def _bind(lib: ctypes.CDLL) -> None:
    void = ctypes.c_void_p
    i32 = ctypes.c_int
    f32 = ctypes.c_float
    size = ctypes.c_size_t
    lib.engine_open.restype = i32
    lib.engine_close.restype = None
    lib.engine_alloc.argtypes = [size]
    lib.engine_alloc.restype = void
    lib.engine_free.argtypes = [void]
    lib.engine_h2d.argtypes = [void, void, size]
    lib.engine_h2d.restype = i32
    lib.engine_d2h.argtypes = [void, void, size]
    lib.engine_d2h.restype = i32
    lib.engine_sync.restype = i32
    pairs = {
        "engine_linear": [void, void, void, void, i32, i32, i32],
        "engine_linear_i8": [void, void, void, void, i32, i32, i32],
        "engine_linear_f16": [void, void, void, i32, i32, i32],
        "engine_pack_head": [void, void, i32, i32, i32, i32],
        "engine_unpack_head": [void, void, i32, i32, i32, i32],
        "engine_transpose_f16": [void, void, i32, i32],
        "engine_softmax_rows": [void, i32, i32, f32],
        "engine_bias": [void, void, i32, i32],
        "engine_layernorm": [void, void, void, void, i32, i32, f32],
        "engine_rmsnorm": [void, void, void, i32, i32, f32],
        "engine_gelu": [void, void, i32],
        "engine_silu": [void, void, i32],
        "engine_modulate": [void, void, void, void, i32, i32],
        "engine_add": [void, void, void, i32],
        "engine_gate": [void, void, void, void, i32, i32],
        "engine_mul": [void, void, void, i32],
        "engine_rope": [void, void, i32, i32, i32, i32],
        "engine_attend": [void, void, void, void, void, void, i32, i32, i32, i32, f32],
        "engine_im2col": [void, void, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32],
        "engine_scatter_conv": [void, void, void, i32, i32, i32, i32, i32, i32],
        "engine_channel_rms": [void, void, void, i32, i32],
        "engine_silu_f32": [void, void, i32],
        "engine_add_f32": [void, void, void, i32],
        "engine_linear_f32": [void, void, void, void, i32, i32, i32],
        "engine_linear_i8_f32": [void, void, void, void, i32, i32, i32],
        "engine_rmsnorm_f32": [void, void, void, i32, i32, f32],
        "engine_gelu_f32": [void, void, i32],
        "engine_mul_f32": [void, void, void, i32],
        "engine_attend_f32": [void, void, void, void, void, void, i32, i32, i32, i32, f32],
    }
    for name, args in pairs.items():
        function = getattr(lib, name)
        function.argtypes = args
        function.restype = i32
