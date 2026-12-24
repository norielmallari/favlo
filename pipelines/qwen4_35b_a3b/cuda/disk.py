"""Positioned reads and writes for the CUDA pack."""

from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path

_IO = threading.Lock()


def open_read(path: Path) -> int:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    return os.open(path, flags)


def open_write(path: Path) -> int:
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
    return os.open(path, flags, 0o644)


def read_at(fd: int, nbytes: int, offset: int) -> bytes:
    reader = getattr(os, "pread", None)
    if reader is not None:
        return reader(fd, nbytes, offset)
    with _IO:
        os.lseek(fd, offset, os.SEEK_SET)
        chunks: list[bytes] = []
        left = nbytes
        while left:
            got = os.read(fd, left)
            if not got:
                break
            chunks.append(got)
            left -= len(got)
        return b"".join(chunks)


def write_at(fd: int, data: bytes | memoryview, offset: int) -> None:
    writer = getattr(os, "pwrite", None)
    if writer is not None:
        writer(fd, data, offset)
        return
    with _IO:
        os.lseek(fd, offset, os.SEEK_SET)
        view = memoryview(data)
        while view:
            wrote = os.write(fd, view)
            if wrote <= 0:
                message = f"short write at {offset}"
                raise OSError(message)
            view = view[wrote:]


def free_bytes(path: Path) -> int:
    target = path if path.exists() else path.parent
    return int(shutil.disk_usage(target).free)
