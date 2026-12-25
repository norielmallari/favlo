"""Host calls into the CUDA step. Activations travel as host arrays."""

from __future__ import annotations

import ctypes

import numpy as np

from wan22_ti2v_5b.cuda import engine

_PINNED: set[int] = set()
_CACHE: dict[int, int] = {}
_KEEP: list[np.ndarray] = []
_F16: dict[int, np.ndarray] = {}
_CONV: dict[int, np.ndarray] = {}


def pin(array: np.ndarray) -> np.ndarray:
    if id(array) not in _PINNED:
        _PINNED.add(id(array))
        _KEEP.append(array)
    return array


def release() -> None:
    for pointer in _CACHE.values():
        engine.free(pointer)
    _CACHE.clear()
    _PINNED.clear()
    _KEEP.clear()
    _F16.clear()
    _CONV.clear()


def _as_f16(values: np.ndarray) -> np.ndarray:
    found = _F16.get(id(values))
    if found is not None:
        return found
    array = np.ascontiguousarray(values, dtype=np.float16)
    if id(values) in _PINNED:
        _F16[id(values)] = array
        _KEEP.append(values)
    return array


def _upload_f16(values: np.ndarray) -> tuple[int, int]:
    array = _as_f16(values)
    pointer = engine.alloc(array.nbytes)
    engine.h2d(pointer, array, array.nbytes)
    return pointer, array.nbytes


def _resident_f16(values: np.ndarray) -> tuple[int, bool]:
    array = _as_f16(values)
    if id(values) in _PINNED:
        found = _CACHE.get(id(values))
        if found is not None:
            return found, False
        pointer, _ = _upload_f16(array)
        _CACHE[id(values)] = pointer
        return pointer, False
    pointer, _ = _upload_f16(array)
    return pointer, True


def _resident_bytes(values: np.ndarray) -> tuple[int, bool]:
    array = values if values.flags.c_contiguous else np.ascontiguousarray(values)
    if id(values) in _PINNED:
        found = _CACHE.get(id(values))
        if found is not None:
            return found, False
        pointer = engine.alloc(max(array.nbytes, 1))
        if array.nbytes:
            engine.h2d(pointer, array, array.nbytes)
        _CACHE[id(values)] = pointer
        return pointer, False
    pointer, _ = _upload_u8(array.view(np.uint8) if array.dtype != np.uint8 else array)
    return pointer, True


def _resident_f32(values: np.ndarray) -> tuple[int, bool]:
    if id(values) in _PINNED:
        found = _CACHE.get(id(values))
        if found is not None:
            return found, False
        pointer, _ = _upload_f32(values)
        _CACHE[id(values)] = pointer
        return pointer, False
    pointer, _ = _upload_f32(values)
    return pointer, True


def _drop(pointer: int, owned: bool) -> None:
    if owned:
        engine.free(pointer)


def _upload_f32(values: np.ndarray) -> tuple[int, int]:
    array = np.ascontiguousarray(values, dtype=np.float32)
    pointer = engine.alloc(array.nbytes)
    engine.h2d(pointer, array, array.nbytes)
    return pointer, array.nbytes


def _upload_u8(values: np.ndarray) -> tuple[int, int]:
    array = np.ascontiguousarray(values, dtype=np.uint8)
    pointer = engine.alloc(max(array.nbytes, 1))
    if array.nbytes:
        engine.h2d(pointer, array, array.nbytes)
    return pointer, array.nbytes


def _download_f16(pointer: int, shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    host = np.empty(count, dtype=np.float16)
    engine.d2h(host.ctypes.data_as(ctypes.c_void_p), pointer, host.nbytes)
    return host.reshape(shape).astype(np.float32)


def _download_f32(pointer: int, shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    host = np.empty(count, dtype=np.float32)
    engine.d2h(host.ctypes.data_as(ctypes.c_void_p), pointer, host.nbytes)
    return host.reshape(shape)


def qk_norm(rows: np.ndarray, weight: np.ndarray) -> np.ndarray:
    scale = np.asarray(weight, dtype=np.float32).reshape(-1)
    if scale.shape[0] == rows.shape[1]:
        return rmsnorm(rows, scale)
    tokens = rows.shape[0]
    grouped = rows.reshape(tokens * (rows.shape[1] // scale.shape[0]), scale.shape[0])
    return rmsnorm(grouped, scale).reshape(rows.shape)


def linear_i4(
    rows: np.ndarray,
    codes: np.ndarray,
    scales: np.ndarray,
    bias: np.ndarray | None = None,
    logical_k: int | None = None,
) -> np.ndarray:
    data = np.ascontiguousarray(rows, dtype=np.float16)
    if logical_k is not None and data.shape[1] != logical_k:
        data = data[:, :logical_k]
    tokens, inner = data.shape
    stored_k = int(codes.shape[1]) * 2
    if inner != stored_k:
        padded = np.zeros((tokens, stored_k), dtype=np.float16)
        padded[:, :inner] = data
        data = padded
        inner = stored_k
    out_n = int(codes.shape[0])
    code_ptr, code_owned = _resident_bytes(codes)
    scale_ptr, scale_owned = _resident_f16(scales)
    src_ptr, _ = _upload_f16(data)
    dst = engine.alloc(tokens * out_n * 2)
    try:
        engine.call(
            "engine_linear",
            ctypes.c_void_p(code_ptr),
            ctypes.c_void_p(scale_ptr),
            ctypes.c_void_p(src_ptr),
            ctypes.c_void_p(dst),
            out_n,
            inner,
            tokens,
        )
        if bias is not None:
            bias_ptr, bias_owned = _resident_f16(bias if id(bias) in _PINNED else np.asarray(bias).reshape(-1)[:out_n])
            try:
                engine.call(
                    "engine_bias",
                    ctypes.c_void_p(dst),
                    ctypes.c_void_p(bias_ptr),
                    tokens,
                    out_n,
                )
            finally:
                _drop(bias_ptr, bias_owned)
        return _download_f16(dst, (tokens, out_n))
    finally:
        _drop(code_ptr, code_owned)
        _drop(scale_ptr, scale_owned)
        engine.free(src_ptr)
        engine.free(dst)


def linear_i8(
    rows: np.ndarray,
    codes: np.ndarray,
    scales: np.ndarray,
    bias: np.ndarray | None = None,
    logical_k: int | None = None,
) -> np.ndarray:
    data = np.ascontiguousarray(rows, dtype=np.float16)
    if logical_k is not None and data.shape[1] != logical_k:
        data = data[:, :logical_k]
    tokens, inner = data.shape
    stored_k = int(codes.shape[1])
    if inner != stored_k:
        padded = np.zeros((tokens, stored_k), dtype=np.float16)
        padded[:, :inner] = data
        data = padded
        inner = stored_k
    out_n = int(codes.shape[0])
    code_ptr, code_owned = _resident_bytes(codes)
    scale_ptr, scale_owned = _resident_f16(scales)
    src_ptr, _ = _upload_f16(data)
    dst = engine.alloc(tokens * out_n * 2)
    try:
        engine.call(
            "engine_linear_i8",
            ctypes.c_void_p(code_ptr),
            ctypes.c_void_p(scale_ptr),
            ctypes.c_void_p(src_ptr),
            ctypes.c_void_p(dst),
            out_n,
            inner,
            tokens,
        )
        if bias is not None:
            bias_ptr, bias_owned = _resident_f16(bias if id(bias) in _PINNED else np.asarray(bias).reshape(-1)[:out_n])
            try:
                engine.call(
                    "engine_bias",
                    ctypes.c_void_p(dst),
                    ctypes.c_void_p(bias_ptr),
                    tokens,
                    out_n,
                )
            finally:
                _drop(bias_ptr, bias_owned)
        return _download_f16(dst, (tokens, out_n))
    finally:
        _drop(code_ptr, code_owned)
        _drop(scale_ptr, scale_owned)
        engine.free(src_ptr)
        engine.free(dst)


def linear_f16(rows: np.ndarray, weight: np.ndarray, bias: np.ndarray | None) -> np.ndarray:
    data = np.ascontiguousarray(rows, dtype=np.float16)
    tokens, inner = data.shape
    out_n = int(weight.shape[0])
    weight_ptr, weight_owned = _resident_f16(weight)
    src_ptr, _ = _upload_f16(data)
    dst = engine.alloc(tokens * out_n * 2)
    try:
        engine.call(
            "engine_linear_f16",
            ctypes.c_void_p(weight_ptr),
            ctypes.c_void_p(src_ptr),
            ctypes.c_void_p(dst),
            out_n,
            inner,
            tokens,
        )
        if bias is not None:
            bias_ptr, bias_owned = _resident_f16(bias if id(bias) in _PINNED else np.asarray(bias).reshape(-1)[:out_n])
            try:
                engine.call(
                    "engine_bias",
                    ctypes.c_void_p(dst),
                    ctypes.c_void_p(bias_ptr),
                    tokens,
                    out_n,
                )
            finally:
                _drop(bias_ptr, bias_owned)
        return _download_f16(dst, (tokens, out_n))
    finally:
        _drop(weight_ptr, weight_owned)
        engine.free(src_ptr)
        engine.free(dst)


def layernorm(
    rows: np.ndarray,
    weight: np.ndarray | None = None,
    bias: np.ndarray | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    data = np.ascontiguousarray(rows, dtype=np.float16)
    tokens, width = data.shape
    src, _ = _upload_f16(data)
    dst = engine.alloc(data.nbytes)
    weight_ptr = ctypes.c_void_p()
    bias_ptr = ctypes.c_void_p()
    held: list[int] = []
    try:
        if weight is not None:
            pointer, _ = _upload_f16(weight)
            held.append(pointer)
            weight_ptr = ctypes.c_void_p(pointer)
        if bias is not None:
            pointer, _ = _upload_f16(bias)
            held.append(pointer)
            bias_ptr = ctypes.c_void_p(pointer)
        engine.call(
            "engine_layernorm",
            ctypes.c_void_p(src),
            weight_ptr,
            bias_ptr,
            ctypes.c_void_p(dst),
            tokens,
            width,
            ctypes.c_float(eps),
        )
        return _download_f16(dst, data.shape)
    finally:
        engine.free(src)
        engine.free(dst)
        for pointer in held:
            engine.free(pointer)


def rmsnorm(rows: np.ndarray, weight: np.ndarray | None, eps: float = 1e-6) -> np.ndarray:
    data = np.ascontiguousarray(rows, dtype=np.float16)
    tokens, width = data.shape
    src, _ = _upload_f16(data)
    dst = engine.alloc(data.nbytes)
    weight_ptr = ctypes.c_void_p()
    held = 0
    try:
        if weight is not None:
            held, _ = _upload_f16(weight)
            weight_ptr = ctypes.c_void_p(held)
        engine.call(
            "engine_rmsnorm",
            ctypes.c_void_p(src),
            weight_ptr,
            ctypes.c_void_p(dst),
            tokens,
            width,
            ctypes.c_float(eps),
        )
        return _download_f16(dst, data.shape)
    finally:
        engine.free(src)
        engine.free(dst)
        if held:
            engine.free(held)


def gelu(values: np.ndarray) -> np.ndarray:
    data = np.ascontiguousarray(values, dtype=np.float16)
    src, _ = _upload_f16(data)
    dst = engine.alloc(data.nbytes)
    try:
        engine.call("engine_gelu", ctypes.c_void_p(src), ctypes.c_void_p(dst), int(data.size))
        return _download_f16(dst, data.shape)
    finally:
        engine.free(src)
        engine.free(dst)


def silu(values: np.ndarray) -> np.ndarray:
    data = np.ascontiguousarray(values, dtype=np.float16)
    src, _ = _upload_f16(data)
    dst = engine.alloc(data.nbytes)
    try:
        engine.call("engine_silu", ctypes.c_void_p(src), ctypes.c_void_p(dst), int(data.size))
        return _download_f16(dst, data.shape)
    finally:
        engine.free(src)
        engine.free(dst)


def modulate(rows: np.ndarray, shift: np.ndarray, scale: np.ndarray) -> np.ndarray:
    data = np.ascontiguousarray(rows, dtype=np.float16)
    tokens, width = data.shape
    src, _ = _upload_f16(data)
    shift_ptr, _ = _upload_f16(shift)
    scale_ptr, _ = _upload_f16(scale)
    dst = engine.alloc(data.nbytes)
    try:
        engine.call(
            "engine_modulate",
            ctypes.c_void_p(src),
            ctypes.c_void_p(shift_ptr),
            ctypes.c_void_p(scale_ptr),
            ctypes.c_void_p(dst),
            tokens,
            width,
        )
        return _download_f16(dst, data.shape)
    finally:
        engine.free(src)
        engine.free(shift_ptr)
        engine.free(scale_ptr)
        engine.free(dst)


def add(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(left, dtype=np.float16)
    b = np.ascontiguousarray(right, dtype=np.float16)
    left_ptr, _ = _upload_f16(a)
    right_ptr, _ = _upload_f16(b)
    dst = engine.alloc(a.nbytes)
    try:
        engine.call(
            "engine_add",
            ctypes.c_void_p(left_ptr),
            ctypes.c_void_p(right_ptr),
            ctypes.c_void_p(dst),
            int(a.size),
        )
        return _download_f16(dst, a.shape)
    finally:
        engine.free(left_ptr)
        engine.free(right_ptr)
        engine.free(dst)


def gate(residual: np.ndarray, update: np.ndarray, scale: np.ndarray) -> np.ndarray:
    base = np.ascontiguousarray(residual, dtype=np.float16)
    delta = np.ascontiguousarray(update, dtype=np.float16)
    tokens, width = base.shape
    base_ptr, _ = _upload_f16(base)
    delta_ptr, _ = _upload_f16(delta)
    scale_ptr, _ = _upload_f16(scale)
    dst = engine.alloc(base.nbytes)
    try:
        engine.call(
            "engine_gate",
            ctypes.c_void_p(base_ptr),
            ctypes.c_void_p(delta_ptr),
            ctypes.c_void_p(scale_ptr),
            ctypes.c_void_p(dst),
            tokens,
            width,
        )
        return _download_f16(dst, base.shape)
    finally:
        engine.free(base_ptr)
        engine.free(delta_ptr)
        engine.free(scale_ptr)
        engine.free(dst)


def mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(left, dtype=np.float16)
    b = np.ascontiguousarray(right, dtype=np.float16)
    left_ptr, _ = _upload_f16(a)
    right_ptr, _ = _upload_f16(b)
    dst = engine.alloc(a.nbytes)
    try:
        engine.call(
            "engine_mul",
            ctypes.c_void_p(left_ptr),
            ctypes.c_void_p(right_ptr),
            ctypes.c_void_p(dst),
            int(a.size),
        )
        return _download_f16(dst, a.shape)
    finally:
        engine.free(left_ptr)
        engine.free(right_ptr)
        engine.free(dst)


def rope(rows: np.ndarray, tables: np.ndarray, height: int, width: int) -> np.ndarray:
    data = np.ascontiguousarray(rows, dtype=np.float16)
    tokens = data.shape[0]
    heads = data.shape[1] // 128
    src, _ = _upload_f16(data)
    table_ptr, _ = _upload_f32(tables)
    try:
        engine.call(
            "engine_rope",
            ctypes.c_void_p(src),
            ctypes.c_void_p(table_ptr),
            tokens,
            heads,
            height,
            width,
        )
        return _download_f16(src, data.shape)
    finally:
        engine.free(src)
        engine.free(table_ptr)


def _softmax_rows(scores: np.ndarray) -> np.ndarray:
    peak = np.max(scores, axis=1, keepdims=True)
    exp = np.exp(scores - peak)
    return exp / np.sum(exp, axis=1, keepdims=True)


def attend(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    *,
    heads: int,
    scale: float,
    bias: np.ndarray | None = None,
    key_mask: np.ndarray | None = None,
) -> np.ndarray:
    q = np.ascontiguousarray(query, dtype=np.float16)
    k = np.ascontiguousarray(key, dtype=np.float16)
    v = np.ascontiguousarray(value, dtype=np.float16)
    queries, width = q.shape
    keys = k.shape[0]
    dim = width // heads
    if bias is None and key_mask is None:
        q_ptr, _ = _upload_f16(q)
        k_ptr, _ = _upload_f16(k)
        v_ptr, _ = _upload_f16(v)
        dst = engine.alloc(q.nbytes)
        q_head = engine.alloc(queries * dim * 2)
        k_head = engine.alloc(keys * dim * 2)
        v_head = engine.alloc(keys * dim * 2)
        v_t = engine.alloc(dim * keys * 2)
        scores = engine.alloc(queries * keys * 2)
        mixed = engine.alloc(queries * dim * 2)
        try:
            for head in range(heads):
                engine.call(
                    "engine_pack_head",
                    ctypes.c_void_p(q_ptr),
                    ctypes.c_void_p(q_head),
                    queries,
                    width,
                    dim,
                    head,
                )
                engine.call(
                    "engine_pack_head",
                    ctypes.c_void_p(k_ptr),
                    ctypes.c_void_p(k_head),
                    keys,
                    width,
                    dim,
                    head,
                )
                engine.call(
                    "engine_pack_head",
                    ctypes.c_void_p(v_ptr),
                    ctypes.c_void_p(v_head),
                    keys,
                    width,
                    dim,
                    head,
                )
                engine.call(
                    "engine_linear_f16",
                    ctypes.c_void_p(k_head),
                    ctypes.c_void_p(q_head),
                    ctypes.c_void_p(scores),
                    keys,
                    dim,
                    queries,
                )
                engine.call(
                    "engine_softmax_rows",
                    ctypes.c_void_p(scores),
                    queries,
                    keys,
                    ctypes.c_float(scale),
                )
                engine.call(
                    "engine_transpose_f16",
                    ctypes.c_void_p(v_head),
                    ctypes.c_void_p(v_t),
                    keys,
                    dim,
                )
                engine.call(
                    "engine_linear_f16",
                    ctypes.c_void_p(v_t),
                    ctypes.c_void_p(scores),
                    ctypes.c_void_p(mixed),
                    dim,
                    keys,
                    queries,
                )
                engine.call(
                    "engine_unpack_head",
                    ctypes.c_void_p(mixed),
                    ctypes.c_void_p(dst),
                    queries,
                    width,
                    dim,
                    head,
                )
            return _download_f16(dst, q.shape)
        finally:
            engine.free(q_ptr)
            engine.free(k_ptr)
            engine.free(v_ptr)
            engine.free(dst)
            engine.free(q_head)
            engine.free(k_head)
            engine.free(v_head)
            engine.free(v_t)
            engine.free(scores)
            engine.free(mixed)
    q = q.astype(np.float32)
    k = k.astype(np.float32)
    v = v.astype(np.float32)
    mixed_host = np.empty((queries, width), dtype=np.float32)
    mask = None if key_mask is None else np.asarray(key_mask, dtype=bool).reshape(-1)
    bias_rows = None if bias is None else np.asarray(bias, dtype=np.float32)
    for head in range(heads):
        start = head * dim
        stop = start + dim
        scored = linear_f16(q[:, start:stop], k[:, start:stop], None)
        scored *= np.float32(scale)
        if bias_rows is not None:
            scored += bias_rows[head]
        if mask is not None:
            scored[:, ~mask] = np.float32(-1.0e30)
        mixed_host[:, start:stop] = linear_f16(
            _softmax_rows(scored),
            np.ascontiguousarray(v[:, start:stop].T),
            None,
        )
    return mixed_host


def conv3d(
    hidden: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    stride: tuple[int, int, int] = (1, 1, 1),
    padding: tuple[int, int, int] = (0, 0, 0),
    out_size: tuple[int, int, int] | None = None,
) -> np.ndarray:
    volume = np.ascontiguousarray(hidden, dtype=np.float32)
    kernel = np.ascontiguousarray(weight, dtype=np.float32)
    if kernel.ndim == 4:
        kernel = kernel[:, :, None, :, :]
        stride = (1, stride[1], stride[2])
        padding = (0, padding[1], padding[2])
    ic, frames, height, width = volume.shape
    oc, _ic, kt, kh, kw = kernel.shape
    st, sh, sw = stride
    pt, ph, pw = padding
    if out_size is None:
        ot = (frames + 2 * pt - kt) // st + 1
        oh = (height + 2 * ph - kh) // sh + 1
        ow = (width + 2 * pw - kw) // sw + 1
    else:
        ot, oh, ow = out_size
    sites = ot * oh * ow
    taps = ic * kt * kh * kw
    tile = 4096
    input_ptr, _ = _upload_f32(volume)
    matrix = _CONV.get(id(weight))
    if matrix is None:
        matrix = pin(np.ascontiguousarray(kernel.reshape(oc, taps), dtype=np.float16))
        _CONV[id(weight)] = matrix
        _KEEP.append(weight)
    weight_ptr, weight_owned = _resident_f16(matrix)
    bias_ptr, bias_owned = _resident_f32(bias if id(bias) in _PINNED else np.ascontiguousarray(bias, dtype=np.float32).reshape(-1))
    output = engine.alloc(oc * sites * 4)
    columns = engine.alloc(tile * taps * 2)
    rows = engine.alloc(tile * oc * 2)
    try:
        for site0 in range(0, sites, tile):
            count = min(tile, sites - site0)
            engine.call(
                "engine_im2col",
                ctypes.c_void_p(input_ptr),
                ctypes.c_void_p(columns),
                ic,
                frames,
                height,
                width,
                kt,
                kh,
                kw,
                ot,
                oh,
                ow,
                st,
                sh,
                sw,
                pt,
                ph,
                pw,
                site0,
                count,
            )
            engine.call(
                "engine_linear_f16",
                ctypes.c_void_p(weight_ptr),
                ctypes.c_void_p(columns),
                ctypes.c_void_p(rows),
                oc,
                taps,
                count,
            )
            engine.call(
                "engine_scatter_conv",
                ctypes.c_void_p(rows),
                ctypes.c_void_p(bias_ptr),
                ctypes.c_void_p(output),
                oc,
                count,
                site0,
                ot,
                oh,
                ow,
            )
        return _download_f32(output, (oc, ot, oh, ow))
    finally:
        engine.free(input_ptr)
        _drop(weight_ptr, weight_owned)
        _drop(bias_ptr, bias_owned)
        engine.free(output)
        engine.free(columns)
        engine.free(rows)


def channel_rms(frame: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    data = np.ascontiguousarray(frame, dtype=np.float32)
    channels, height, width = data.shape
    src, _ = _upload_f32(data)
    scale, _ = _upload_f32(np.asarray(gamma, dtype=np.float32).reshape(-1))
    dst = engine.alloc(data.nbytes)
    try:
        engine.call(
            "engine_channel_rms",
            ctypes.c_void_p(src),
            ctypes.c_void_p(scale),
            ctypes.c_void_p(dst),
            channels,
            height * width,
        )
        return _download_f32(dst, data.shape)
    finally:
        engine.free(src)
        engine.free(scale)
        engine.free(dst)


def silu_f32(values: np.ndarray) -> np.ndarray:
    data = np.ascontiguousarray(values, dtype=np.float32)
    src, _ = _upload_f32(data)
    dst = engine.alloc(data.nbytes)
    try:
        engine.call("engine_silu_f32", ctypes.c_void_p(src), ctypes.c_void_p(dst), int(data.size))
        return _download_f32(dst, data.shape)
    finally:
        engine.free(src)
        engine.free(dst)


def linear_i4_f32(
    rows: np.ndarray,
    codes: np.ndarray,
    scales: np.ndarray,
    bias: np.ndarray | None = None,
    logical_k: int | None = None,
) -> np.ndarray:
    data = np.ascontiguousarray(rows, dtype=np.float32)
    if logical_k is not None and data.shape[1] != logical_k:
        data = data[:, :logical_k]
    tokens, inner = data.shape
    stored_k = int(codes.shape[1]) * 2
    if inner != stored_k:
        padded = np.zeros((tokens, stored_k), dtype=np.float32)
        padded[:, :inner] = data
        data = padded
        inner = stored_k
    out_n = int(codes.shape[0])
    code_ptr, code_owned = _resident_bytes(codes)
    scale_ptr, scale_owned = _resident_f32(scales)
    src_ptr, _ = _upload_f32(data)
    dst = engine.alloc(tokens * out_n * 4)
    try:
        engine.call(
            "engine_linear_f32",
            ctypes.c_void_p(code_ptr),
            ctypes.c_void_p(scale_ptr),
            ctypes.c_void_p(src_ptr),
            ctypes.c_void_p(dst),
            out_n,
            inner,
            tokens,
        )
        values = _download_f32(dst, (tokens, out_n))
        if bias is not None:
            values = values + np.asarray(bias, dtype=np.float32).reshape(1, -1)[:, :out_n]
        return values
    finally:
        _drop(code_ptr, code_owned)
        _drop(scale_ptr, scale_owned)
        engine.free(src_ptr)
        engine.free(dst)


def linear_i8_f32(
    rows: np.ndarray,
    codes: np.ndarray,
    scales: np.ndarray,
    bias: np.ndarray | None = None,
    logical_k: int | None = None,
) -> np.ndarray:
    data = np.ascontiguousarray(rows, dtype=np.float32)
    if logical_k is not None and data.shape[1] != logical_k:
        data = data[:, :logical_k]
    tokens, inner = data.shape
    stored_k = int(codes.shape[1])
    if inner != stored_k:
        padded = np.zeros((tokens, stored_k), dtype=np.float32)
        padded[:, :inner] = data
        data = padded
        inner = stored_k
    out_n = int(codes.shape[0])
    code_ptr, code_owned = _resident_bytes(codes)
    scale_ptr, scale_owned = _resident_f32(scales)
    src_ptr, _ = _upload_f32(data)
    dst = engine.alloc(tokens * out_n * 4)
    try:
        engine.call(
            "engine_linear_i8_f32",
            ctypes.c_void_p(code_ptr),
            ctypes.c_void_p(scale_ptr),
            ctypes.c_void_p(src_ptr),
            ctypes.c_void_p(dst),
            out_n,
            inner,
            tokens,
        )
        values = _download_f32(dst, (tokens, out_n))
        if bias is not None:
            values = values + np.asarray(bias, dtype=np.float32).reshape(1, -1)[:, :out_n]
        return values
    finally:
        _drop(code_ptr, code_owned)
        _drop(scale_ptr, scale_owned)
        engine.free(src_ptr)
        engine.free(dst)


def rmsnorm_f32(rows: np.ndarray, weight: np.ndarray | None, eps: float = 1e-6) -> np.ndarray:
    data = np.ascontiguousarray(rows, dtype=np.float32)
    tokens, width = data.shape
    src, _ = _upload_f32(data)
    dst = engine.alloc(data.nbytes)
    weight_ptr = ctypes.c_void_p()
    held = 0
    try:
        if weight is not None:
            held, _ = _upload_f32(weight)
            weight_ptr = ctypes.c_void_p(held)
        engine.call(
            "engine_rmsnorm_f32",
            ctypes.c_void_p(src),
            weight_ptr,
            ctypes.c_void_p(dst),
            tokens,
            width,
            ctypes.c_float(eps),
        )
        return _download_f32(dst, data.shape)
    finally:
        engine.free(src)
        engine.free(dst)
        if held:
            engine.free(held)


def gelu_f32(values: np.ndarray) -> np.ndarray:
    data = np.ascontiguousarray(values, dtype=np.float32)
    src, _ = _upload_f32(data)
    dst = engine.alloc(data.nbytes)
    try:
        engine.call("engine_gelu_f32", ctypes.c_void_p(src), ctypes.c_void_p(dst), int(data.size))
        return _download_f32(dst, data.shape)
    finally:
        engine.free(src)
        engine.free(dst)


def mul_f32(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(left, dtype=np.float32)
    b = np.ascontiguousarray(right, dtype=np.float32)
    left_ptr, _ = _upload_f32(a)
    right_ptr, _ = _upload_f32(b)
    dst = engine.alloc(a.nbytes)
    try:
        engine.call(
            "engine_mul_f32",
            ctypes.c_void_p(left_ptr),
            ctypes.c_void_p(right_ptr),
            ctypes.c_void_p(dst),
            int(a.size),
        )
        return _download_f32(dst, a.shape)
    finally:
        engine.free(left_ptr)
        engine.free(right_ptr)
        engine.free(dst)


def attend_f32(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    *,
    heads: int,
    scale: float,
    bias: np.ndarray | None = None,
    key_mask: np.ndarray | None = None,
) -> np.ndarray:
    q = np.ascontiguousarray(query, dtype=np.float32)
    k = np.ascontiguousarray(key, dtype=np.float32)
    v = np.ascontiguousarray(value, dtype=np.float32)
    queries, width = q.shape
    keys = k.shape[0]
    dim = width // heads
    q_ptr, _ = _upload_f32(q)
    k_ptr, _ = _upload_f32(k)
    v_ptr, _ = _upload_f32(v)
    dst = engine.alloc(q.nbytes)
    bias_ptr = ctypes.c_void_p()
    mask_ptr = ctypes.c_void_p()
    held: list[int] = []
    try:
        if bias is not None:
            pointer, _ = _upload_f32(bias)
            held.append(pointer)
            bias_ptr = ctypes.c_void_p(pointer)
        if key_mask is not None:
            pointer, _ = _upload_u8(np.asarray(key_mask, dtype=np.uint8))
            held.append(pointer)
            mask_ptr = ctypes.c_void_p(pointer)
        engine.call(
            "engine_attend_f32",
            ctypes.c_void_p(q_ptr),
            ctypes.c_void_p(k_ptr),
            ctypes.c_void_p(v_ptr),
            bias_ptr,
            mask_ptr,
            ctypes.c_void_p(dst),
            queries,
            keys,
            dim,
            heads,
            ctypes.c_float(scale),
        )
        return _download_f32(dst, q.shape)
    finally:
        engine.free(q_ptr)
        engine.free(k_ptr)
        engine.free(v_ptr)
        engine.free(dst)
        for pointer in held:
            engine.free(pointer)


def add_f32(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(left, dtype=np.float32)
    b = np.ascontiguousarray(right, dtype=np.float32)
    left_ptr, _ = _upload_f32(a)
    right_ptr, _ = _upload_f32(b)
    dst = engine.alloc(a.nbytes)
    try:
        engine.call(
            "engine_add_f32",
            ctypes.c_void_p(left_ptr),
            ctypes.c_void_p(right_ptr),
            ctypes.c_void_p(dst),
            int(a.size),
        )
        return _download_f32(dst, a.shape)
    finally:
        engine.free(left_ptr)
        engine.free(right_ptr)
        engine.free(dst)
