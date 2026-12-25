"""CUDA pack sizes for Qwen4-35B-A3B.

Routed experts are Q4_K. Language linears whose inner width is a multiple of
32 are Q8_0. Vision linears stay nearest int8 with one fp32 scale per row.
Norms, biases, the embedding, the convolutions, and the n-gram table stay
fp16 in the pack. Remaining language linears whose inner width is a multiple
of 32 are Q8_0. MTP is absent from this pack.
"""

from __future__ import annotations

PIPELINE = "qwen4_35b_a3b"
REPO = "Qwen/Qwen4-35B-A3B"
STEM = "Qwen4-35B-A3B"
RECORD = f"{STEM}-int4"
ALIGN = 128
PREAD_CHUNK = 8 * 1024 * 1024
HIDDEN = 2048
STREAMS = 4
STREAM = HIDDEN * STREAMS
LAYERS = 40
EXPERTS = 256
TOP_K = 8
EXPERT_INTER = 512
GATE_UP_ROWS = 1024
DOWN_ROWS = 2048
VOCAB = 248320
EOS = 248044
GDN_HEADS = 32
GDN_KEY_HEADS = 16
GDN_DIM = 128
QSA_HEADS = 16
QSA_KV = 2
QSA_DIM = 256
QSA_ROTARY = 64
INDEX_HEADS = 4
INDEX_DIM = 128
INDEX_RATIO = 4
INDEX_BUDGET = 2048
VISION_HIDDEN = 1152
VISION_HEADS = 16
VISION_HEAD = 72
VISION_INTER = 4304
VISION_DEPTH = 27
VISION_OUT = 2048
PATCH = 16
TEMPORAL = 2
MERGE = 2
MAX_PATCHES = 8192
NGRAM_ROW = 128
NGRAM_STRIDE = NGRAM_ROW + 4
NGRAM_HALF_STRIDE = NGRAM_ROW * 2
KV_HEAD = 256
KV_BLOCK = 32
KV_SCALES = KV_HEAD // KV_BLOCK
KV_CODES = KV_HEAD
KV_RECORD = KV_CODES + KV_SCALES * 4
KV_PLANES = 20
CONTEXT_STEP = 4096
CONTEXT_CAP = 131072
ROPE_THETA = 10_000_000.0
RMS_EPS = 1e-6


def align_up(nbytes: int, boundary: int = ALIGN) -> int:
    return (int(nbytes) + boundary - 1) // boundary * boundary


def int8_bytes(rows: int, inner: int) -> int:
    """Codes plus one fp32 scale per row."""
    return int(rows) * int(inner) + int(rows) * 4


def int4_bytes(rows: int, inner: int) -> int:
    """Packed nibbles plus one fp32 scale per row. ``inner`` is even."""
    if int(inner) % 2:
        message = "int4 inner dimension must be even"
        raise ValueError(message)
    return int(rows) * (int(inner) // 2) + int(rows) * 4


def q4k_bytes(rows: int, inner: int) -> int:
    """Q4_K superblocks: 256 weights in 144 bytes."""
    if int(inner) % 256:
        message = "Q4_K inner dimension must be a multiple of 256"
        raise ValueError(message)
    return int(rows) * (int(inner) // 256) * 144


def q8_0_bytes(rows: int, inner: int) -> int:
    """Q8_0 blocks: 32 weights in 34 bytes."""
    if int(inner) % 32:
        message = "Q8_0 inner dimension must be a multiple of 32"
        raise ValueError(message)
    return int(rows) * (int(inner) // 32) * 34


def expert_image_bytes() -> int:
    """One routed expert: gate-up then down, both Q4_K."""
    return q4k_bytes(GATE_UP_ROWS, HIDDEN) + q4k_bytes(DOWN_ROWS, EXPERT_INTER)


INT4_IMAGE = expert_image_bytes()
Q4K_GATE = q4k_bytes(GATE_UP_ROWS, HIDDEN)
LANGUAGE_EXPERTS = LAYERS * EXPERTS


def atlas_bytes() -> int:
    return LANGUAGE_EXPERTS * INT4_IMAGE


def kv_bytes(positions: int) -> int:
    """Ten QSA layers, key and value, two heads, int8 codes and block scales."""
    return KV_PLANES * 2 * int(positions) * KV_RECORD


def record_name() -> str:
    return RECORD
