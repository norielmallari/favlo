"""Load ``engine.dll`` and launch this package's CUDA kernels."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

from favlo.host import cuda_home

_ROOT = Path(__file__).resolve().parent
_DLL = _ROOT / "engine.dll"
_SOURCE = _ROOT / "kernels.cu"
_LIB: ctypes.WinDLL | None = None


def compile_engine() -> Path:
    """Build ``engine.dll`` for sm_86, sm_89, and sm_120."""
    home = cuda_home()
    if home is None:
        message = "CUDA toolkit is not installed"
        raise FileNotFoundError(message)
    nvcc = home / "bin" / "nvcc.exe"
    if not nvcc.is_file():
        found = list(home.glob("bin/**/nvcc.exe"))
        if not found:
            message = "nvcc is not in the CUDA toolkit"
            raise FileNotFoundError(message)
        nvcc = found[0]
    command = [
        str(nvcc),
        "-shared",
        "-o",
        str(_DLL),
        str(_SOURCE),
        "-gencode",
        "arch=compute_86,code=sm_86",
        "-gencode",
        "arch=compute_89,code=sm_89",
        "-gencode",
        "arch=compute_120,code=sm_120",
        "--compiler-options",
        "/MD",
        "-O3",
    ]
    _run_nvcc(command)
    probe()
    return _DLL


def _vcvars() -> Path | None:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.is_file():
        found = subprocess.check_output(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            text=True,
        ).strip()
        if found:
            bat = Path(found) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if bat.is_file():
                return bat
    roots = [
        Path(r"C:\Program Files\Microsoft Visual Studio"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
    ]
    for root in roots:
        if not root.is_dir():
            continue
        found = sorted(root.glob("*/*/VC/Auxiliary/Build/vcvars64.bat"))
        if found:
            return found[-1]
        found = sorted(root.glob("*/VC/Auxiliary/Build/vcvars64.bat"))
        if found:
            return found[-1]
    return None


def _run_nvcc(command: list[str]) -> None:
    if shutil_which("cl.exe"):
        subprocess.run(command, check=True)
        return
    vcvars = _vcvars()
    if vcvars is None:
        message = "MSVC cl.exe is not on PATH and vcvars64.bat was not found"
        raise FileNotFoundError(message)
    subprocess.run(["cmd", "/c", "call", str(vcvars), "&&", *command], check=True)


def shutil_which(name: str) -> str | None:
    from shutil import which

    return which(name)


def library() -> ctypes.WinDLL:
    global _LIB
    if _LIB is None:
        if not _DLL.is_file():
            compile_engine()
        _LIB = ctypes.WinDLL(str(_DLL))
        _bind(_LIB)
        status = int(_LIB.q4_init())
        if status != 0:
            message = f"CUDA init failed ({status})"
            raise RuntimeError(message)
    return _LIB


def probe() -> None:
    lib = ctypes.WinDLL(str(_DLL))
    _bind(lib)
    if int(lib.q4_init()) != 0:
        message = "CUDA init failed"
        raise RuntimeError(message)
    if int(lib.q4_probe()) != 0:
        message = "CUDA probe dispatch failed"
        raise RuntimeError(message)
    lib.q4_shutdown()


def _bind(lib: ctypes.WinDLL) -> None:
    lib.q4_init.restype = ctypes.c_int
    lib.q4_shutdown.restype = None
    lib.q4_probe.restype = ctypes.c_int
    lib.q4_alloc.argtypes = [ctypes.c_size_t]
    lib.q4_alloc.restype = ctypes.c_void_p
    lib.q4_free.argtypes = [ctypes.c_void_p]
    lib.q4_host_alloc.argtypes = [ctypes.c_size_t]
    lib.q4_host_alloc.restype = ctypes.c_void_p
    lib.q4_host_free.argtypes = [ctypes.c_void_p]
    lib.q4_host_register.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.q4_host_register.restype = ctypes.c_int
    lib.q4_host_unregister.argtypes = [ctypes.c_void_p]
    lib.q4_mem_free.restype = ctypes.c_size_t
    lib.q4_h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.q4_h2d.restype = ctypes.c_int
    lib.q4_h2d_async.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.q4_h2d_async.restype = ctypes.c_int
    lib.q4_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.q4_d2h.restype = ctypes.c_int
    lib.q4_d2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.q4_d2d.restype = ctypes.c_int
    lib.q4_zero.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.q4_zero.restype = ctypes.c_int
    lib.q4_sync.restype = ctypes.c_int
    launches = {
        "q4_embed": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_embed_i8": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_copy": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_expand": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_rmsnorm": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_rmsnorm4": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_gemv_i8": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_gemm_i8": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_gemv_f16": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_gemm_f16": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_gemv_i4": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_silu": [ctypes.c_void_p, ctypes.c_int],
        "q4_silu_div": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float],
        "q4_sigmoid": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_mul": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_add": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_mean_gated": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_inject": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_residual": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_conv": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_gdn": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ],
        "q4_split_q": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p],
        "q4_rope": [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float],
        "q4_store_kv": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_attend": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_router": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_gemm_i4": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_gather": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_scatter_axpy": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_count_inc": [ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_swiglu_rows": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_shared_rows": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ],
        "q4_shared_i8": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        "q4_shared_rows_i8": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ],
        "q4_swiglu": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_axpy": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int],
        "q4_shared": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p],
        "q4_ple_gate": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p],
        "q4_ple_conv": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ],
        "q4_ngram": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_ngram_i8": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_argmax": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_sample": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint,
            ctypes.c_float,
        ],
        "q4_ban": [ctypes.c_void_p, ctypes.c_int],
        "q4_presence": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int],
        "q4_repeat": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int],
        "q4_vision_ln": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_vision_attn": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ],
        "q4_gelu": [ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_bias": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_index_score": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_vision_split": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ],
        "q4_vision_pos": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_vision_merge": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_index_pool": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_index_rope": [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float],
        "q4_index_rope_blocks": [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float],
        "q4_index_prep_rows": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_index_rope_rows": [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
        ],
        "q4_index_score_rows": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_index_topk_rows": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_index_expand_rows": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_index_topk": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_index_expand": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_attend_sparse": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_attend_sparse_rows": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_conv_rows": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_gdn_rows": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_split_q_rows": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_rope_rows": [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
        ],
        "q4_store_kv_rows": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_attend_rows": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_quant_f16": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_quant_act": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_gemm_i8_wmma": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_unpack_i4": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_moe_decode": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ],
        "q4_experts_cpu": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ],
        "q4_gemm_i4_wmma": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_gemv_i8_dp4a": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_gemv_i8_q": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_gemv_i4_dp4a": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_ple_gate_rows": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ],
        "q4_shared_decode": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        "q4_moe_hist": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_moe_pack": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_gemv_q4k": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_unpack_q4k": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_gemv_q8_0": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_gemv_q8_0_dp4a": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_gemv_q8_0_q": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_unpack_q8_0": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_compact_q8_0": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_gemm_q8_wmma": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_gemm_q8_0": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ],
        "q4_quant_f16_q8_0": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "q4_shared_q8_0": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p],
        "q4_shared_rows_q8_0": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int],
        "q4_shared_decode_q8": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ],
        "q4_gather_expert": [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ],
    }
    for name, args in launches.items():
        getattr(lib, name).argtypes = args
        getattr(lib, name).restype = ctypes.c_int


def check(status: int, what: str) -> None:
    if int(status) != 0:
        message = f"{what} failed ({status})"
        raise RuntimeError(message)


def ptr(value) -> ctypes.c_void_p:
    if isinstance(value, ctypes.c_void_p):
        return value
    return ctypes.c_void_p(int(value))
