"""Compile this package's shader library and dispatch NAX matmuls."""

from __future__ import annotations

import ctypes
from pathlib import Path

import Metal

from favlo.memory import bind
from favlo.memory import memory as weights

_SHADER = Path(__file__).resolve().parent / "shaders" / "kernels.metal"
_TILE = {"matmul_f16": (64, 64), "matmul_fp4": (32, 128), "matmul_fp8": (32, 128)}
_NAMES = (
    "matmul_f16",
    "matmul_fp4",
    "matmul_fp8",
    "matmul_fp4_experts",
    "matmul_fp8_experts",
    "gemv_fp4_experts",
    "gemv_fp8_experts",
    "gemv_fp4_x4_experts",
    "gemv_fp8_x4_experts",
    "gemv_mixed_x4",
    "gemv_fp4_pure",
    "router8_f16",
    "router8_rows",
    "zero_f16",
    "shared_scale",
    "shared_scale_rows",
    "swiglu_experts",
    "accumulate_experts",
    "embed_f16",
    "rmsnorm_f16",
    "rmsnorm_heads",
    "cast_f32_f16",
    "add_f16",
    "silu_f16",
    "mul_f16",
    "sigmoid_f16",
    "gdn_token",
    "gdn_fused",
    "conv_span",
    "l2_rows",
    "gdn_gates_rows",
    "gdn_span",
    "conv4",
    "conv_silu",
    "gqa_query",
    "argmax_f32",
    "argmax_partial",
    "argmax_final",
    "sample_nucleus",
    "presence_f32",
    "repetition_f32",
    "ban_logit",
    "bias_logits",
    "swiglu",
    "mean_gated",
    "residual_write",
    "rope_partial",
    "sigmoid_mul",
    "copy_f16",
    "copy_f16x4",
    "copy_u32",
    "silu_div",
    "inject_scales",
    "l2_heads",
    "repeat_heads",
    "gdn_gates",
    "split_q_gate",
    "split_rows",
    "rope_rows",
    "store_kv_rows",
    "rope_neo",
    "rmsnorm_mul",
    "conv_roll",
    "add_scalar",
    "sigmoid_add",
    "gemv_f16",
    "gemv_fp8_half",
    "gemv_gdn_in",
    "gemv_fp8_part",
    "gemv_fp8_reduce",
    "gemv_fp8_f32",
    "gemv_fp8_short",
    "rmsnorm4",
    "gemv_f32",
    "embed_rows",
    "expand_streams",
    "rmsnorm_streams",
    "mean_gated_rows",
    "cast_strided",
    "swiglu_rows",
    "scatter_add",
    "scatter_f32",
    "gather_f16",
    "ngram_restore",
    "ngram_half",
    "ple_gate",
    "ple_conv_span",
    "zero_f32",
    "zero_u32",
    "route_count",
    "route_bases",
    "route_fill",
    "route_tiles",
    "gather_routed",
    "routed_gate",
    "routed_down",
    "routed_gate_fp4",
    "routed_down_fp4",
    "routed_scatter",
    "inject_rows",
    "attend_rows",
    "pack_queries",
    "copy_rows",
    "attend_clear",
    "attend_window",
    "transpose_half",
    "attend_add",
    "attend_store",
    "attend_split",
    "attend_split_fp8",
    "store_kv_fp8",
    "dequant_rows",
    "dequant_transposed",
    "copy_fp8_window",
    "attend_combine",
    "vision_layernorm",
    "vision_residual",
    "vision_gelu_erf",
    "vision_gelu_tanh",
    "vision_cast_half",
    "vision_add_bias",
    "vision_tail_f16",
    "vision_split_qkv",
    "vision_rope72",
    "vision_attend72",
    "vision_pos",
    "vision_pad_weight",
    "vision_pack_head",
    "vision_copy_win",
    "vision_attend_clear",
    "vision_attend_window",
    "vision_transpose_128",
    "vision_attend_add",
    "vision_attend_store",
    "count_routes",
)


def _size(width: int, height: int = 1, depth: int = 1):
    return Metal.MTLSizeMake(width, height, depth)


class Library:
    def __init__(self) -> None:
        self.device = weights.device
        options = Metal.MTLCompileOptions.alloc().init()
        options.setLanguageVersion_((4 << 16) + 1)
        library, error = self.device.newLibraryWithSource_options_error_(
            _SHADER.read_text(), options, None
        )
        if library is None:
            message = f"shader compile failed: {error}"
            raise RuntimeError(message)
        self.pipelines = {}
        for name in _NAMES:
            function = library.newFunctionWithName_(name)
            if function is None:
                message = f"shader is missing {name}"
                raise RuntimeError(message)
            state, error = self.device.newComputePipelineStateWithFunction_error_(function, None)
            if state is None:
                message = f"pipeline {name} failed: {error}"
                raise RuntimeError(message)
            self.pipelines[name] = state
        self.queue = weights.make_queue()

    def encode(self):
        import objc

        command = weights.command_buffer(self.queue)
        with objc.autorelease_pool():
            encoder = command.computeCommandEncoder()
        return command, encoder

    def matmul(
        self,
        encoder,
        kind: str,
        activation,
        weight,
        destination,
        rows: int,
        cols: int,
        inner: int,
        *,
        scale=None,
        out_stride: int | None = None,
        held: list | None = None,
    ) -> None:
        tile_m, tile_n = _TILE[kind]
        padded_rows = ((rows + tile_m - 1) // tile_m) * tile_m
        padded_cols = ((cols + tile_n - 1) // tile_n) * tile_n
        stride = padded_cols if out_stride is None else max(out_stride, padded_cols)
        state = self.pipelines[kind]
        encoder.setComputePipelineState_(state)
        self._span(encoder, 0, activation)
        self._span(encoder, 1, weight)
        values = (padded_rows, padded_cols, inner, stride)
        if scale is None:
            self._span(encoder, 2, destination)
            base = 3
        else:
            self._span(encoder, 2, scale)
            self._span(encoder, 3, destination)
            base = 4
        self._uints(encoder, base, values, held)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(
            _size(max(padded_cols // tile_n, 1), max(padded_rows // tile_m, 1), 1),
            _size(128, 1, 1),
        )

    def _span(self, encoder, index: int, item) -> None:
        if isinstance(item, tuple):
            bind(encoder, index, item[0], int(item[1]))
            return
        bind(encoder, index, item)

    def _uints(self, encoder, index: int, values: tuple[int, ...], held: list | None) -> None:
        for offset, value in enumerate(values):
            raw = ctypes.c_uint32(int(value))
            if held is not None:
                held.append(raw)
            encoder.setBytes_length_atIndex_(raw, 4, index + offset)
