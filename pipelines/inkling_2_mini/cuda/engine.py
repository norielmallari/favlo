"""Load the language-step library."""

from __future__ import annotations

import ctypes
import os

import numpy as np

from favlo.host import cuda_home
from inkling_2_mini.cuda.checks import shipped_engine

_LIB: ctypes.CDLL | None = None


def library() -> ctypes.CDLL:
    """The compiled step. The driver supplies the CUDA runtime."""
    global _LIB
    if _LIB is not None:
        return _LIB
    home = cuda_home()
    if home is not None and os.name == "nt":
        folder = home / "bin" / "x64"
        if folder.is_dir():
            os.add_dll_directory(str(folder))
    lib = ctypes.CDLL(str(shipped_engine()))
    _bind(lib)
    if lib.engine_open() != 0:
        message = "CUDA device did not open"
        raise RuntimeError(message)
    _LIB = lib
    return lib


def _bind(lib: ctypes.CDLL) -> None:
    void = ctypes.c_void_p
    integer = ctypes.c_int
    number = ctypes.c_float
    size = ctypes.c_size_t
    lib.engine_open.restype = integer
    lib.engine_open.argtypes = []
    lib.engine_close.restype = None
    lib.engine_close.argtypes = []
    lib.engine_sync.restype = integer
    lib.engine_sync.argtypes = []
    lib.engine_alloc.restype = void
    lib.engine_alloc.argtypes = [size]
    lib.engine_free.restype = None
    lib.engine_free.argtypes = [void]
    lib.engine_host.restype = void
    lib.engine_host.argtypes = [size]
    lib.engine_host_free.restype = None
    lib.engine_host_free.argtypes = [void]
    for name in ("engine_h2d", "engine_d2h"):
        fn = getattr(lib, name)
        fn.restype = integer
        fn.argtypes = [void, void, size]
    lib.engine_zero.restype = integer
    lib.engine_zero.argtypes = [void, size]
    lib.engine_gemm.restype = integer
    lib.engine_gemm.argtypes = [void, void, void, integer, integer, integer]
    lib.engine_dequant_nvfp4.restype = integer
    lib.engine_dequant_nvfp4.argtypes = [void, void, number, void, integer, integer]
    lib.engine_dequant_mxfp8.restype = integer
    lib.engine_dequant_mxfp8.argtypes = [void, void, void, integer, integer]
    lib.engine_gemm_nvfp4.restype = integer
    lib.engine_gemm_nvfp4.argtypes = [void, void, number, void, void, integer, integer, integer]
    lib.engine_gemm_mxfp8.restype = integer
    lib.engine_gemm_mxfp8.argtypes = [void, void, void, void, integer, integer, integer]
    lib.engine_rmsnorm.restype = integer
    lib.engine_rmsnorm.argtypes = [void, void, void, integer, integer, number]
    lib.engine_gemm32.restype = integer
    lib.engine_gemm32.argtypes = [void, void, void, integer, integer, integer, integer]
    lib.engine_gemm32_batched.restype = integer
    lib.engine_gemm32_batched.argtypes = [void, void, void, integer, integer, integer, integer]
    lib.engine_d2d.restype = integer
    lib.engine_d2d.argtypes = [void, void, size]
    for name, args in (
        ("engine_cast_f16", [void, void, integer, integer]),
        ("engine_softcap", [void, integer, integer, number]),
        ("engine_conv_tail", [void, void, integer, integer, integer]),
        ("engine_route", [void, void, void, void, integer]),
        ("engine_swiglu", [void, void, integer, integer]),
        ("engine_gather", [void, void, void, integer, integer]),
    ):
        fn = getattr(lib, name)
        fn.restype = integer
        fn.argtypes = args
    lib.engine_rmsnorm_f32.restype = integer
    lib.engine_rmsnorm_f32.argtypes = [void, void, void, integer, integer, integer, integer, integer, integer, number]
    lib.engine_mix.restype = integer
    lib.engine_mix.argtypes = [void] * 10 + [integer, integer, integer, integer, number, number, integer, integer, integer]
    lib.engine_pair.restype = integer
    lib.engine_pair.argtypes = [void, void, void, integer, integer, integer, number]
    lib.engine_blend.restype = integer
    lib.engine_blend.argtypes = [void, void, void, void, integer, integer]
    lib.engine_attn_prep.restype = integer
    lib.engine_attn_prep.argtypes = [void] * 13 + [integer, integer, integer, integer, number, number, number]
    lib.engine_attend.restype = integer
    lib.engine_attend.argtypes = [void, void, void, void, void, void, integer, integer, integer, integer]
    lib.engine_conv_add.restype = integer
    lib.engine_conv_add.argtypes = [void, void, void, void, integer, integer]
    lib.engine_scatter.restype = integer
    lib.engine_scatter.argtypes = [void, void, void, void, integer, integer]
    lib.engine_quant_f32.restype = integer
    lib.engine_quant_f32.argtypes = [void, void, void, integer, integer]
    lib.engine_quant_f16_rows.restype = integer
    lib.engine_quant_f16_rows.argtypes = [void, void, void, integer, integer]
    lib.engine_gemv_i8.restype = integer
    lib.engine_gemv_i8.argtypes = [void, void, void, void, void, integer, integer, integer]


class Engine:
    """One device and the step library."""

    def __init__(self) -> None:
        self.lib = library()

    def alloc(self, nbytes: int) -> int:
        ptr = self.lib.engine_alloc(nbytes)
        if not ptr:
            message = f"device allocation of {nbytes} bytes failed"
            raise MemoryError(message)
        return int(ptr)

    def free(self, ptr: int) -> None:
        self.lib.engine_free(ptr)

    def sync(self) -> None:
        code = self.lib.engine_sync()
        if code != 0:
            message = f"CUDA sync failed ({code})"
            raise RuntimeError(message)

    def zero(self, ptr: int, nbytes: int) -> None:
        code = self.lib.engine_zero(ptr, nbytes)
        if code != 0:
            message = f"device zero failed ({code})"
            raise RuntimeError(message)

    def h2d(self, ptr: int, array: np.ndarray) -> None:
        blob = np.ascontiguousarray(array)
        code = self.lib.engine_h2d(ptr, blob.ctypes.data, blob.nbytes)
        if code != 0:
            message = f"host to device copy failed ({code})"
            raise RuntimeError(message)

    def d2h(self, ptr: int, array: np.ndarray) -> None:
        code = self.lib.engine_d2h(array.ctypes.data, ptr, array.nbytes)
        if code != 0:
            message = f"device to host copy failed ({code})"
            raise RuntimeError(message)
        self.sync()

    def gemm(self, x: int, w: int, y: int, m: int, n: int, k: int) -> None:
        code = self.lib.engine_gemm(x, w, y, m, n, k)
        if code != 0:
            message = f"gemm failed ({code})"
            raise RuntimeError(message)

    def dequant_nvfp4(
        self, packed: int, scales: int, global_scale: float, out: int, rows: int, cols: int
    ) -> None:
        code = self.lib.engine_dequant_nvfp4(packed, scales, global_scale, out, rows, cols)
        if code != 0:
            message = f"nvfp4 dequant failed ({code})"
            raise RuntimeError(message)

    def rmsnorm(self, x: int, gamma: int, y: int, tokens: int, width: int, eps: float) -> None:
        self._code("rmsnorm", self.lib.engine_rmsnorm(x, gamma, y, tokens, width, eps))

    def gemm_nvfp4(
        self, packed: int, scales: int, global_scale: float, act: int, dest: int, tokens: int, rows: int, cols: int
    ) -> None:
        self._code(
            "gemm_nvfp4",
            self.lib.engine_gemm_nvfp4(packed, scales, global_scale, act, dest, tokens, rows, cols),
        )

    def gemm_mxfp8(
        self, codes: int, scales: int, act: int, dest: int, tokens: int, rows: int, cols: int
    ) -> None:
        self._code(
            "gemm_mxfp8",
            self.lib.engine_gemm_mxfp8(codes, scales, act, dest, tokens, rows, cols),
        )

    def gemm32(self, x: int, w: int, y: int, m: int, n: int, k: int, ldc: int) -> None:
        self._code("gemm32", self.lib.engine_gemm32(x, w, y, m, n, k, ldc))

    def quant_f32(self, source: int, codes: int, scales: int, tokens: int, inner: int) -> None:
        self._code(
            "quant_f32", self.lib.engine_quant_f32(source, codes, scales, tokens, inner)
        )

    def quant_f16_rows(self, source: int, codes: int, scales: int, rows: int, inner: int) -> None:
        self._code(
            "quant_f16_rows", self.lib.engine_quant_f16_rows(source, codes, scales, rows, inner)
        )

    def gemv_i8(
        self, weight: int, scale: int, codes: int, code_scale: int, dest: int, tokens: int, rows: int, inner: int
    ) -> None:
        self._code(
            "gemv_i8",
            self.lib.engine_gemv_i8(weight, scale, codes, code_scale, dest, tokens, rows, inner),
        )

    def gemm32_batched(self, x: int, w: int, y: int, batch: int, m: int, n: int, k: int) -> None:
        self._code(
            "gemm32_batched", self.lib.engine_gemm32_batched(x, w, y, batch, m, n, k)
        )

    def d2d(self, dst: int, src: int, nbytes: int) -> None:
        self._code("d2d", self.lib.engine_d2d(dst, src, nbytes))

    def _code(self, name: str, code: int) -> None:
        if code != 0:
            message = f"{name} failed ({code})"
            raise RuntimeError(message)

