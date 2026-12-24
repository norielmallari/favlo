"""Sequential pack files and the pread that opens them.

``resident.bin``, ``experts.bin``, ``vision.bin``, and ``mtp.bin`` are one
forward scan of 8 MiB reads. ``ngram.bin`` stays on SSD. A request reads the
rows its token ids name. Rows that still fit in the host cache are not read
again.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from collections import OrderedDict
from pathlib import Path

from qwen4_35b_a3b.portable.codec import NGRAM_STRIDE, PREAD_CHUNK

_IO = threading.Lock()
_F_RDAHEAD = 45
_LIBC = None
_FCNTL = None

if sys.platform == "darwin":
    import fcntl

    _FCNTL = fcntl
    _LIBC = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    _LIBC.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
    _LIBC.pread.restype = ctypes.c_ssize_t


def open_read(path: Path) -> int:
    """Open ``path`` for binary reads."""
    flags = os.O_RDONLY
    binary = getattr(os, "O_BINARY", 0)
    return os.open(path, flags | binary)


def fsync_file(path: Path) -> None:
    """Flush ``path``. Windows refuses ``fsync`` on a read-only handle."""
    flags = os.O_RDWR | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_dir(path: Path) -> None:
    """Flush a directory entry. Windows has no directory ``fsync``."""
    if sys.platform == "win32":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_at(fd: int, nbytes: int, offset: int) -> bytes:
    """Read ``nbytes`` at ``offset``."""
    view = bytearray(nbytes)
    pread_into(fd, memoryview(view), offset, chunk=max(nbytes, 1))
    return bytes(view)


def _copy_at(fd: int, address: int, nbytes: int, offset: int) -> None:
    copied = 0
    if _LIBC is not None:
        while copied < nbytes:
            got = _LIBC.pread(fd, address + copied, nbytes - copied, offset + copied)
            if got < 0:
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error), "pread")
            if got == 0:
                message = "pread ended before the requested bytes"
                raise OSError(message)
            copied += int(got)
        return
    with _IO:
        os.lseek(fd, offset, os.SEEK_SET)
        while copied < nbytes:
            chunk = os.read(fd, nbytes - copied)
            if not chunk:
                message = "pread ended before the requested bytes"
                raise OSError(message)
            ctypes.memmove(address + copied, chunk, len(chunk))
            copied += len(chunk)


def pread_into(
    fd: int,
    view: memoryview,
    offset: int = 0,
    *,
    chunk: int = PREAD_CHUNK,
    on_chunk=None,
) -> None:
    """Copy ``len(view)`` bytes from ``fd`` at ``offset`` into ``view``.

    ``on_chunk`` receives the bytes just copied. The n-gram read leaves it unset.
    """
    remaining = len(view)
    cursor = int(offset)
    while remaining:
        step = min(chunk, remaining)
        start = len(view) - remaining
        window = view[start : start + step]
        address = ctypes.addressof(ctypes.c_char.from_buffer(window))
        _copy_at(fd, address, step, cursor)
        cursor += step
        remaining -= step
        if on_chunk is not None:
            on_chunk(step)


def advise_sequential(fd: int) -> None:
    """Ask the kernel to read ahead on this descriptor."""
    if _FCNTL is None:
        return
    try:
        _FCNTL.fcntl(fd, _F_RDAHEAD, 1)
    except OSError:
        return


def advise_random(fd: int) -> None:
    """Turn read-ahead off. N-gram rows are not a sequential scan."""
    if _FCNTL is None:
        return
    try:
        _FCNTL.fcntl(fd, _F_RDAHEAD, 0)
    except OSError:
        return


def pread_file(path: Path, view: memoryview, *, chunk: int = PREAD_CHUNK, on_chunk=None) -> None:
    """Read a whole sequential file into ``view`` with read-ahead enabled."""
    fd = open_read(path)
    try:
        advise_sequential(fd)
        pread_into(fd, view, 0, chunk=chunk, on_chunk=on_chunk)
    finally:
        os.close(fd)


class RowCache:
    """Least-recently-used n-gram rows. The cap is host bytes, not row count."""

    def __init__(self, cap: int, stride: int = NGRAM_STRIDE) -> None:
        self.cap = max(int(cap), 0)
        self.stride = int(stride)
        self._rows: OrderedDict[int, bytes] = OrderedDict()
        self._bytes = 0

    def get(self, row: int) -> bytes | None:
        found = self._rows.get(int(row))
        if found is None:
            return None
        self._rows.move_to_end(int(row))
        return found

    def put(self, row: int, blob: bytes) -> None:
        cost = len(blob) + 256
        if cost > self.cap:
            return
        key = int(row)
        old = self._rows.pop(key, None)
        if old is not None:
            self._bytes -= len(old) + 256
        while self._rows and self._bytes + cost > self.cap:
            _dropped, previous = self._rows.popitem(last=False)
            self._bytes -= len(previous) + 256
        self._rows[key] = blob
        self._bytes += cost

    def __len__(self) -> int:
        return len(self._rows)


def read_rows(
    fd: int,
    row_ids: list[int],
    destination: memoryview,
    cache: RowCache | None = None,
    *,
    stride: int = NGRAM_STRIDE,
    workers: int = 16,
) -> None:
    """Copy each named row to its list index. A cached row is not read again."""
    count = len(row_ids)
    if count == 0:
        return
    if len(destination) < count * stride:
        message = "row destination is shorter than the requested rows"
        raise ValueError(message)
    missing: list[int] = []
    places: list[list[int]] = []
    index_of: dict[int, int] = {}
    for index, row in enumerate(row_ids):
        found = None if cache is None else cache.get(row)
        if found is not None:
            destination[index * stride : (index + 1) * stride] = found
            continue
        slot = index_of.get(row)
        if slot is None:
            index_of[row] = len(missing)
            missing.append(row)
            places.append([index])
        else:
            places[slot].append(index)
    if not missing:
        return
    raw = bytearray(len(missing) * stride)
    pread_exact(fd, missing, memoryview(raw), stride=stride, workers=workers)
    for slot, row in enumerate(missing):
        blob = bytes(raw[slot * stride : (slot + 1) * stride])
        if cache is not None:
            cache.put(row, blob)
        for index in places[slot]:
            destination[index * stride : (index + 1) * stride] = blob


def coalesce_rows(row_ids: list[int]) -> list[tuple[int, int]]:
    """Sorted unique rows as ``(first, count)`` runs."""
    if not row_ids:
        return []
    ordered = sorted(set(row_ids))
    runs: list[tuple[int, int]] = []
    start = previous = ordered[0]
    for row in ordered[1:]:
        if row == previous + 1:
            previous = row
            continue
        runs.append((start, previous - start + 1))
        start = previous = row
    runs.append((start, previous - start + 1))
    return runs


def pread_exact(
    fd: int,
    row_ids: list[int],
    destination: memoryview,
    *,
    stride: int = NGRAM_STRIDE,
    workers: int = 4,
) -> None:
    """Copy each named row to its list index. A long list uses several readers."""
    count = len(row_ids)
    if count == 0:
        return
    if len(destination) < count * stride:
        message = "row destination is shorter than the requested rows"
        raise ValueError(message)
    holder = ctypes.c_char.from_buffer(destination)
    base = ctypes.addressof(holder)
    width = 1 if count < 128 or _LIBC is None else max(1, workers)
    step = (count + width - 1) // width
    errors: list[BaseException] = []

    def copy(start: int, stop: int) -> None:
        try:
            for index in range(start, stop):
                _copy_at(fd, base + index * stride, stride, row_ids[index] * stride)
        except BaseException as exc:
            errors.append(exc)

    if width == 1:
        copy(0, count)
    else:
        threads = [
            threading.Thread(target=copy, args=(start, min(count, start + step)))
            for start in range(0, count, step)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    if errors:
        raise errors[0]


def pread_indexed(
    fd: int,
    row_ids: list[int],
    destination: memoryview,
    *,
    stride: int = NGRAM_STRIDE,
    window: int = 1024 * 1024,
) -> None:
    """Place each row at its list index. Each read is one sequential ``window``.

    A short row read never reaches streaming throughput. Rows that share a
    window are taken from that one read.
    """
    count = len(row_ids)
    if count == 0:
        return
    if len(destination) < count * stride:
        message = "row destination is shorter than the requested rows"
        raise ValueError(message)
    size = os.fstat(fd).st_size
    order = sorted(range(count), key=row_ids.__getitem__)
    scratch = bytearray(window + stride)
    cursor = 0
    while cursor < count:
        aligned = (row_ids[order[cursor]] * stride // window) * window
        limit = min(size, aligned + window)
        last = cursor
        while last < count:
            off = row_ids[order[last]] * stride
            if off >= limit:
                break
            last += 1
        if last == cursor:
            message = "n-gram row is past the end of the file"
            raise OSError(message)
        end = limit
        for index in range(cursor, last):
            end = max(end, row_ids[order[index]] * stride + stride)
        end = min(size, end)
        span = end - aligned
        view = memoryview(scratch)[:span]
        pread_into(fd, view, aligned, chunk=PREAD_CHUNK)
        for index in range(cursor, last):
            off = row_ids[order[index]] * stride
            local = off - aligned
            dest = order[index] * stride
            destination[dest : dest + stride] = view[local : local + stride]
        cursor = last


def pread_rows(
    fd: int,
    row_ids: list[int],
    destination: memoryview,
    *,
    stride: int = NGRAM_STRIDE,
) -> None:
    """Gather rows into ``destination`` packed one stride apart, in sorted order."""
    runs = coalesce_rows(row_ids)
    written = 0
    for first, count in runs:
        nbytes = count * stride
        window = destination[written : written + nbytes]
        pread_into(fd, window, first * stride, chunk=max(nbytes, 1))
        written += nbytes
    if written != len(destination):
        message = "row gather wrote a different length than the destination"
        raise ValueError(message)
