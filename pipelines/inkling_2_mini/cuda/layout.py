"""Sizes from the Inkling 2 Mini config. No weights are read here."""

from __future__ import annotations

HIDDEN = 2304
HEADS = 24
KV_HEADS = 8
HEAD_DIM = 128
D_REL = 16
REL_EXTENT = 1024
LAYERS = 24
EXPERTS = 128
TOP_K = 8
INTERMEDIATE = 1152
VOCAB = 201024
UNPADDED_VOCAB = 200058
EOS = 200006
WINDOW = 1024
ROUTE_SCALE = 8.0
GATE_SOFTCAP = 4.0
UP_SOFTCAP = 25.0
LOGIT_SOFTCAP = 30.0
Q_L2 = 22.627416997969522
REL_L2 = 8.0
EPS = 1e-6
FULL_LAYERS = frozenset({5, 11, 17, 23})
CORE_START = 6
CORE_END = 18
BLOCKS = ((0, 6), (6, 12), (12, 18), (18, 24))
NVFP4_LAYERS = 20
OUTER_SCALE_DENOMINATOR = 2688.0
CONV = 4
CONTEXT_CAP = 65536
CONTEXT_FLOOR = 1024
LOOP_PASSES = 3
GATE_RANK = 64

Q_DIM = HEADS * HEAD_DIM
KV_DIM = KV_HEADS * HEAD_DIM
KV_RECORD = KV_DIM + KV_DIM // 32
REL_DIM = HEADS * D_REL
FUSED = INTERMEDIATE * 2
PAIR = HIDDEN * 2
HEAD_ROWS = (UNPADDED_VOCAB + 63) // 64 * 64
ROW_Q = 0
ROW_REL = Q_DIM
ROW_GATE = Q_DIM + REL_DIM
ROW_K = ROW_GATE + Q_DIM
ROW_V = ROW_K + KV_DIM
ATTN_ROWS = ROW_V + KV_DIM


def visits() -> list[tuple[int, int]]:
    """``(stored layer, visit index)`` for the 48 applications."""
    order: list[tuple[int, int]] = []
    for layer in range(CORE_START):
        order.append((layer, len(order)))
    for _pass in range(LOOP_PASSES):
        for layer in range(CORE_START, CORE_END):
            order.append((layer, len(order)))
    for layer in range(CORE_END, LAYERS):
        order.append((layer, len(order)))
    return order


def nvfp4_expert_bytes() -> int:
    """Packed bytes of one NVFP4 expert, gate-up plus down, including two fp32 scales."""
    w13 = INTERMEDIATE * 2 * (HIDDEN // 2) + INTERMEDIATE * 2 * (HIDDEN // 16) + 4
    w2 = HIDDEN * (INTERMEDIATE // 2) + HIDDEN * (INTERMEDIATE // 16) + 4
    return w13 + w2


def mxfp8_expert_bytes() -> int:
    """Packed bytes of one MXFP8 expert, gate-up plus down."""
    w13 = INTERMEDIATE * 2 * HIDDEN + INTERMEDIATE * 2 * (HIDDEN // 32)
    w2 = HIDDEN * INTERMEDIATE + HIDDEN * (INTERMEDIATE // 32)
    return w13 + w2
