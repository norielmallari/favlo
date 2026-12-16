"""Device prefix for one Qwen4 sequence.

The file stores the filled key/value planes, the Gated DeltaNet state, the
convolution state, and the n-gram history. An exact-length file is refused:
the next prompt prefills the suffix, and that suffix applies its last token
once.
"""

from __future__ import annotations

_EOS = 248044
_PLANES = 40
_POSITION = 512
_NAMES = ("gdn", "conv", "ple")


def plane_offset(plane: int, ctx: int, record: int = _POSITION) -> int:
    """Byte offset of one key or value plane in a cache of ``ctx`` positions."""
    return plane * int(ctx) * int(record)


def pack_planes(raw: bytes, count: int, ctx: int, record: int = _POSITION) -> bytes:
    """The first ``count`` positions of each plane, in plane order."""
    if count > ctx:
        message = f"prompt length {count} is past the {ctx} key cache"
        raise RuntimeError(message)
    width = count * int(record)
    out = bytearray(_PLANES * width)
    for plane in range(_PLANES):
        start = plane_offset(plane, ctx, record)
        out[plane * width : (plane + 1) * width] = raw[start : start + width]
    return bytes(out)


def unpack_planes(packed: bytes, count: int, ctx: int, record: int = _POSITION) -> bytes:
    """Scatter a packed prefix back into a zeroed strided cache."""
    if count > ctx:
        message = f"prompt length {count} is past the {ctx} key cache"
        raise RuntimeError(message)
    width = count * int(record)
    out = bytearray(_PLANES * int(ctx) * int(record))
    for plane in range(_PLANES):
        start = plane_offset(plane, ctx, record)
        out[start : start + width] = packed[plane * width : (plane + 1) * width]
    return bytes(out)


class Adapter:
    """Copy the live sequence to and from a prefix file."""

    def __init__(self, engine) -> None:
        self.engine = engine

    def capture(self):
        from favlo.memory import memory as weights
        from favlo.prefix import Region

        count = int(self.engine.kv_len)
        ctx = int(self.engine.ctx)
        if count > ctx:
            message = f"prompt length {count} is past the {ctx} key cache"
            raise RuntimeError(message)
        record = int(self.engine.kv_record)
        width = count * record
        planes = bytearray(_PLANES * width)
        _read_planes(self.engine, planes, count, ctx, record, width)
        regions = [Region("kv", bytes(planes))]
        for name, handle in self._handles():
            regions.append(Region(name, weights.load(handle, 0, weights.nbytes(handle))))
        return regions

    def install(self, header) -> bool:
        from favlo.memory import memory as weights
        from favlo.prefix import read_regions

        count = len(header.tokens)
        self.engine.ensure(count)
        ctx = int(self.engine.ctx)
        found = read_regions(header, ("kv", *_NAMES))
        if found is None:
            return False
        packed = found["kv"]
        record = int(self.engine.kv_record)
        width = count * record
        if count > ctx or len(packed) != _PLANES * width:
            return False
        _write_planes(self.engine, packed, count, ctx, record, width)
        for name, handle in self._handles():
            weights.store(handle, 0, found[name])
        tokens = [int(token) for token in header.tokens]
        self.engine.tokens = tokens
        self.engine.past = _past(tokens)
        self.engine.kv_len = count
        return True

    def reset(self) -> None:
        from favlo.memory import memory as weights

        self.engine.kv_len = 0
        self.engine.tokens = []
        self.engine.past = [_EOS, _EOS]
        for _name, handle in self._handles():
            weights.zero(handle, 0, weights.nbytes(handle))

    def accept(self, header, prompt) -> bool:
        from favlo.memory import memory as weights

        count = len(header.tokens)
        if count < 1 or count >= len(prompt):
            return False
        if list(header.tokens) != list(prompt[:count]):
            return False
        cache = header.region("kv")
        record = int(self.engine.kv_record)
        if cache is None or cache.length != _PLANES * count * record:
            return False
        for name, handle in self._handles():
            region = header.region(name)
            if region is None or region.length != weights.nbytes(handle):
                return False
        return True

    def _handles(self):
        engine = self.engine
        return (("gdn", engine.gdn), ("conv", engine.conv), ("ple", engine.ple_hist))


def _read_planes(engine, planes: bytearray, count: int, ctx: int, record: int, width: int) -> None:
    from favlo.memory import memory as weights
    from qwen4_35b_a3b.portable.kv import code_bytes, scale_bytes

    if engine.kv_cache != "fp8_e4m3":
        for plane in range(_PLANES):
            blob = weights.load(engine.kv, plane_offset(plane, ctx, record), width)
            planes[plane * width : (plane + 1) * width] = blob
        return
    codes = code_bytes(count)
    scales = scale_bytes(count)
    for plane in range(_PLANES):
        base = plane_offset(plane, ctx, record)
        at = plane * width
        planes[at : at + codes] = weights.load(engine.kv, base, codes)
        planes[at + codes : at + width] = weights.load(engine.kv, base + code_bytes(ctx), scales)


def _write_planes(engine, packed: bytes, count: int, ctx: int, record: int, width: int) -> None:
    from favlo.memory import memory as weights
    from qwen4_35b_a3b.portable.kv import code_bytes, scale_bytes

    if engine.kv_cache != "fp8_e4m3":
        for plane in range(_PLANES):
            blob = packed[plane * width : (plane + 1) * width]
            weights.store(engine.kv, plane_offset(plane, ctx, record), blob)
        return
    codes = code_bytes(count)
    scales = scale_bytes(count)
    for plane in range(_PLANES):
        base = plane_offset(plane, ctx, record)
        at = plane * width
        weights.store(engine.kv, base, packed[at : at + codes])
        weights.store(engine.kv, base + code_bytes(ctx), packed[at + codes : at + width])


def _past(tokens: list[int]) -> list[int]:
    if len(tokens) >= 2:
        return [tokens[-2], tokens[-1]]
    if len(tokens) == 1:
        return [_EOS, tokens[0]]
    return [_EOS, _EOS]
