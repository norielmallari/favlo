"""Device prefix for one Qwen4 sequence.

The file stores the filled key/value planes, the half Gated DeltaNet state, the
convolution state, and the n-gram history. An exact-length file is refused:
the next prompt prefills the suffix, and that suffix applies its last token
once.
"""

from __future__ import annotations

_EOS = 248044
_PLANES = 40
_POSITION = 512
_NAMES = ("gdn", "conv", "ple")


def plane_offset(plane: int, ctx: int) -> int:
    """Byte offset of one key or value plane in a cache of ``ctx`` positions."""
    return plane * int(ctx) * _POSITION


def pack_planes(raw: bytes, count: int, ctx: int) -> bytes:
    """The first ``count`` positions of each plane, in plane order."""
    if count > ctx:
        message = f"prompt length {count} is past the {ctx} key cache"
        raise RuntimeError(message)
    width = count * _POSITION
    out = bytearray(_PLANES * width)
    for plane in range(_PLANES):
        start = plane_offset(plane, ctx)
        out[plane * width : (plane + 1) * width] = raw[start : start + width]
    return bytes(out)


def unpack_planes(packed: bytes, count: int, ctx: int) -> bytes:
    """Scatter a packed prefix back into a zeroed strided cache."""
    if count > ctx:
        message = f"prompt length {count} is past the {ctx} key cache"
        raise RuntimeError(message)
    width = count * _POSITION
    out = bytearray(_PLANES * int(ctx) * _POSITION)
    for plane in range(_PLANES):
        start = plane_offset(plane, ctx)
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
        width = count * _POSITION
        planes = bytearray(_PLANES * width)
        for plane in range(_PLANES):
            blob = weights.load(self.engine.kv, plane_offset(plane, ctx), width)
            planes[plane * width : (plane + 1) * width] = blob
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
        width = count * _POSITION
        if count > ctx or len(packed) != _PLANES * width:
            return False
        for plane in range(_PLANES):
            blob = packed[plane * width : (plane + 1) * width]
            weights.store(self.engine.kv, plane_offset(plane, ctx), blob)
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
        if cache is None or cache.length != _PLANES * count * _POSITION:
            return False
        for name, handle in self._handles():
            region = header.region(name)
            if region is None or region.length != weights.nbytes(handle):
                return False
        return True

    def _handles(self):
        engine = self.engine
        return (("gdn", engine.gdn), ("conv", engine.conv), ("ple", engine.ple_hist))


def _past(tokens: list[int]) -> list[int]:
    if len(tokens) >= 2:
        return [tokens[-2], tokens[-1]]
    if len(tokens) == 1:
        return [_EOS, tokens[0]]
    return [_EOS, _EOS]
