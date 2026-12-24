"""Device prefix for one CUDA Qwen4 sequence.

The file stores the filled int8 key/value planes, the Gated DeltaNet state,
the convolution state, the n-gram history, and the indexer keys. An
exact-length file is refused.
"""

from __future__ import annotations

from qwen4_35b_a3b.cuda.layout import EOS, KV_PLANES, KV_RECORD

_NAMES = ("gdn", "conv", "ple", "index")
_GDN = 30 * 32 * 128 * 128 * 4
_CONV = 30 * 3 * 8192 * 4
_PLE = 9 * 8192 * 4
_PLANES = KV_PLANES * 2
_INDEX = 10
_INDEX_DIM = 128


def pack_planes(raw: bytes, count: int, ctx: int, record: int = KV_RECORD) -> bytes:
    """The first ``count`` positions of each plane, in plane order."""
    if count > ctx:
        message = f"prompt length {count} is past the {ctx} key cache"
        raise RuntimeError(message)
    width = count * int(record)
    out = bytearray(_PLANES * width)
    for plane in range(_PLANES):
        start = plane * int(ctx) * int(record)
        out[plane * width : (plane + 1) * width] = raw[start : start + width]
    return bytes(out)


def unpack_planes(packed: bytes, count: int, ctx: int, record: int = KV_RECORD) -> bytes:
    """Scatter a packed prefix back into a zeroed strided cache."""
    if count > ctx:
        message = f"prompt length {count} is past the {ctx} key cache"
        raise RuntimeError(message)
    width = count * int(record)
    out = bytearray(_PLANES * int(ctx) * int(record))
    for plane in range(_PLANES):
        start = plane * int(ctx) * int(record)
        out[start : start + width] = packed[plane * width : (plane + 1) * width]
    return bytes(out)


class Adapter:
    def __init__(self, engine) -> None:
        self.engine = engine

    def capture(self):
        from favlo.prefix import Region

        count = int(self.engine.kv_len)
        packed = self._pack_kv(count)
        regions = [Region("kv", packed)]
        regions.append(Region("gdn", self.engine._download(self.engine.gdn, _GDN)))
        regions.append(Region("conv", self.engine._download(self.engine.conv, _CONV)))
        regions.append(Region("ple", self.engine._download(self.engine.ple_hist, _PLE)))
        regions.append(Region("index", self._pack_index(count)))
        return regions

    def install(self, header) -> bool:
        from favlo.prefix import read_regions

        count = len(header.tokens)
        self.engine.ensure(count)
        found = read_regions(header, ("kv", *_NAMES))
        if found is None:
            return False
        packed = found["kv"]
        if len(packed) != _PLANES * count * KV_RECORD:
            return False
        if len(found["gdn"]) != _GDN or len(found["conv"]) != _CONV or len(found["ple"]) != _PLE:
            return False
        if len(found["index"]) != _INDEX * count * _INDEX_DIM * 4:
            return False
        self._unpack_kv(packed, count)
        self.engine._upload_bytes(self.engine.gdn, found["gdn"])
        self.engine._upload_bytes(self.engine.conv, found["conv"])
        self.engine._upload_bytes(self.engine.ple_hist, found["ple"])
        self._unpack_index(found["index"], count)
        tokens = [int(token) for token in header.tokens]
        self.engine.tokens = tokens
        self.engine.past = _past(tokens)
        self.engine.kv_len = count
        return True

    def reset(self) -> None:
        self.engine.kv_len = 0
        self.engine.tokens = []
        self.engine.past = [EOS, EOS]
        self.engine._zero(self.engine.gdn, _GDN)
        self.engine._zero(self.engine.conv, _CONV)
        self.engine._zero(self.engine.ple_hist, _PLE)
        self.engine._zero(self.engine.kv, _PLANES * int(self.engine.ctx) * KV_RECORD)
        self.engine._zero(self.engine.index_k, _INDEX * int(self.engine.ctx) * _INDEX_DIM * 4)

    def accept(self, header, prompt) -> bool:
        count = len(header.tokens)
        if count < 1 or count >= len(prompt):
            return False
        if list(header.tokens) != list(prompt[:count]):
            return False
        cache = header.region("kv")
        if cache is None or cache.length != _PLANES * count * KV_RECORD:
            return False
        sizes = {"gdn": _GDN, "conv": _CONV, "ple": _PLE, "index": _INDEX * count * _INDEX_DIM * 4}
        for name, size in sizes.items():
            region = header.region(name)
            if region is None or region.length != size:
                return False
        return True

    def _pack_kv(self, count: int) -> bytes:
        ctx = int(self.engine.ctx)
        width = count * KV_RECORD
        out = bytearray(_PLANES * width)
        for plane in range(_PLANES):
            for pos in range(count):
                blob = self.engine._download(
                    self.engine._at(self.engine.kv, (plane * ctx + pos) * KV_RECORD),
                    KV_RECORD,
                )
                at = plane * width + pos * KV_RECORD
                out[at : at + KV_RECORD] = blob
        return bytes(out)

    def _unpack_kv(self, packed: bytes, count: int) -> None:
        ctx = int(self.engine.ctx)
        width = count * KV_RECORD
        for plane in range(_PLANES):
            for pos in range(count):
                at = plane * width + pos * KV_RECORD
                self.engine._upload_bytes(
                    self.engine._at(self.engine.kv, (plane * ctx + pos) * KV_RECORD),
                    packed[at : at + KV_RECORD],
                )

    def _pack_index(self, count: int) -> bytes:
        ctx = int(self.engine.ctx)
        width = count * _INDEX_DIM * 4
        out = bytearray(_INDEX * width)
        for slot in range(_INDEX):
            blob = self.engine._download(
                self.engine._at(self.engine.index_k, slot * ctx * _INDEX_DIM * 4),
                width,
            )
            out[slot * width : (slot + 1) * width] = blob
        return bytes(out)

    def _unpack_index(self, packed: bytes, count: int) -> None:
        ctx = int(self.engine.ctx)
        width = count * _INDEX_DIM * 4
        for slot in range(_INDEX):
            self.engine._upload_bytes(
                self.engine._at(self.engine.index_k, slot * ctx * _INDEX_DIM * 4),
                packed[slot * width : (slot + 1) * width],
            )


def _past(tokens: list[int]) -> list[int]:
    if len(tokens) >= 2:
        return [tokens[-2], tokens[-1]]
    if len(tokens) == 1:
        return [EOS, tokens[0]]
    return [EOS, EOS]
