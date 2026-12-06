"""Sequential pack files and the pread that opens them.

``resident.bin``, ``experts.bin``, ``vision.bin``, and ``mtp.bin`` are one
forward scan of 8 MiB reads. ``ngram.bin`` stays on SSD. A request reads the
rows its token ids name, coalescing adjacent rows into one ``pread``.
"""

from __future__ import annotations

import ctypes
import fcntl
import os
import threading
from pathlib import Path

from qwen4_35b_a3b.portable.codec import NGRAM_STRIDE, PREAD_CHUNK

_LIBC = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
_LIBC.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
_LIBC.pread.restype = ctypes.c_ssize_t
_F_RDAHEAD = 45


def pread_into(fd: int, view: memoryview, offset: int = 0, *, chunk: int = PREAD_CHUNK) -> None:
    """Copy ``len(view)`` bytes from ``fd`` at ``offset`` into ``view``."""
    remaining = len(view)
    cursor = int(offset)
    while remaining:
        step = min(chunk, remaining)
        start = len(view) - remaining
        window = view[start : start + step]
        copied = 0
        address = ctypes.addressof(ctypes.c_char.from_buffer(window))
        while copied < step:
            got = _LIBC.pread(fd, address + copied, step - copied, cursor + copied)
            if got < 0:
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error), "pread")
            if got == 0:
                message = "pread ended before the requested bytes"
                raise OSError(message)
            copied += int(got)
        cursor += step
        remaining -= step


def advise_sequential(fd: int) -> None:
    """Ask the kernel to read ahead on this descriptor."""
    try:
        fcntl.fcntl(fd, _F_RDAHEAD, 1)
    except OSError:
        return


def pread_file(path: Path, view: memoryview, *, chunk: int = PREAD_CHUNK) -> None:
    """Read a whole sequential file into ``view`` with read-ahead enabled."""
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            fcntl.fcntl(fd, _F_RDAHEAD, 1)
        except OSError:
            pass
        pread_into(fd, view, 0, chunk=chunk)
    finally:
        os.close(fd)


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
    width = 1 if count < 128 else max(1, workers)
    step = (count + width - 1) // width
    errors: list[BaseException] = []

    def copy(start: int, stop: int) -> None:
        try:
            for index in range(start, stop):
                got = _LIBC.pread(fd, base + index * stride, stride, row_ids[index] * stride)
                if got != stride:
                    message = "pread ended before the requested row"
                    raise OSError(message)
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

    A 132-byte read never reaches streaming throughput. Rows that share a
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
