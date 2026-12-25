"""Open the CUDA pack. Experts stay in host memory. N-gram stays on SSD."""

from __future__ import annotations

import array
import ctypes
import json
import os
from pathlib import Path

from qwen4_35b_a3b.cuda.disk import open_read, read_at
from qwen4_35b_a3b.cuda.engine import check, library
from qwen4_35b_a3b.cuda.layout import INT4_IMAGE, LANGUAGE_EXPERTS, NGRAM_HALF_STRIDE, NGRAM_STRIDE, PREAD_CHUNK
from qwen4_35b_a3b.portable.layout import RowCache, read_rows
from qwen4_35b_a3b.portable.progress import LoadRow


class Record:
    def __init__(self, root: Path, owner: str, console=None) -> None:
        self.root = Path(root)
        self.owner = owner
        self.console = console
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest.get("quant") != "q4_k" or self.manifest.get("runtime") != "cuda":
            message = "this folder is not the CUDA Q4_K pack"
            raise ValueError(message)
        self.lib = library()
        self.tensors = {
            item["name"]: item
            for group in ("resident", "vision")
            for item in self.manifest[group]["tensors"]
        }
        expert_bytes = int(self.manifest["experts"]["bytes"])
        if expert_bytes != LANGUAGE_EXPERTS * INT4_IMAGE:
            message = "expert atlas size does not match the Q4_K image"
            raise ValueError(message)
        self._experts_pinned = False
        self._experts_registered = False
        self._expert_chunks = None
        self._expert_host = None
        self._expert_view = None
        pinned = self.lib.q4_host_alloc(expert_bytes)
        self._expert_slabs = None
        self._expert_tail = None
        self._expert_tail_view = None
        self._pinned_bytes = 0
        if pinned:
            self.experts = pinned
            self._experts_pinned = True
            self._pinned_bytes = expert_bytes
        else:
            self._expert_slabs = self._pin_slabs(expert_bytes)
            if self._expert_slabs:
                self.experts = self._expert_slabs[0][0]
                self._experts_pinned = True
                self._pinned_bytes = sum(width for _pointer, width in self._expert_slabs)
                if self._pinned_bytes < expert_bytes:
                    tail = expert_bytes - self._pinned_bytes
                    self._expert_tail = bytearray(tail)
                    self._expert_tail_view = (ctypes.c_char * tail).from_buffer(self._expert_tail)
            else:
                self._expert_host = bytearray(expert_bytes)
                self._expert_view = (ctypes.c_char * expert_bytes).from_buffer(self._expert_host)
                self.experts = ctypes.addressof(self._expert_view)
        if self._expert_slabs:
            self._read_host_slabs(self.root / "experts" / "images.bin", expert_bytes)
        else:
            self._read_host(self.root / "experts" / "images.bin", self.experts, expert_bytes)
        if not self._experts_pinned:
            self._register_expert_chunks(expert_bytes)
            self._experts_registered = bool(self._expert_chunks)
        resident_bytes = int(self.manifest["resident"]["bytes"])
        loading = LoadRow(console, resident_bytes, self.root.name)
        self.resident = self._upload(self.root / "resident.bin", resident_bytes, loading)
        loading.close()
        offsets = array.array("Q")
        offsets.frombytes((self.root / "experts" / "offsets.bin").read_bytes())
        self.offsets = offsets
        self.ngram_fd = open_read(self.root / "ngram.bin")
        self.ngram_stride = int(self.manifest["ngram"]["stride"])
        if self.ngram_stride not in (NGRAM_STRIDE, NGRAM_HALF_STRIDE):
            os.close(self.ngram_fd)
            message = "CUDA pack stores int8 or fp16 n-gram rows"
            raise ValueError(message)
        rows = int(self.manifest["ngram"]["rows"])
        if os.fstat(self.ngram_fd).st_size != rows * self.ngram_stride:
            os.close(self.ngram_fd)
            message = "ngram.bin size does not match the manifest stride"
            raise ValueError(message)
        self.hash = self.manifest.get("hash") or {}
        self.ngram_cache = RowCache(64 * 1024 * 1024, stride=self.ngram_stride)
        self._vision = None

    def close(self) -> None:
        os.close(self.ngram_fd)
        if self.resident:
            self.lib.q4_free(self.resident)
            self.resident = None
        if self._expert_slabs:
            for pointer, _width in self._expert_slabs:
                self.lib.q4_host_free(pointer)
            self._expert_slabs = None
        elif self.experts and self._experts_pinned:
            self.lib.q4_host_free(self.experts)
        elif self.experts and self._experts_registered:
            self.lib.q4_host_unregister(self.experts)
        elif self.experts and getattr(self, "_expert_chunks", None):
            for pointer in self._expert_chunks:
                self.lib.q4_host_unregister(pointer)
        self._expert_tail = None
        self._expert_tail_view = None
        self.experts = None
        self._expert_chunks = None
        self._expert_view = None
        self._expert_host = None
        self.drop_vision()

    def weight(self, name: str):
        item = self.tensors[name]
        handle = self.resident if not name.startswith(("model.visual.", "visual.")) else self.vision()
        return handle, int(item["offset"]), [int(part) for part in item["shape"]], str(item["dtype"])

    def vision(self):
        if self._vision is None:
            nbytes = int(self.manifest["vision"]["bytes"])
            loading = LoadRow(self.console, nbytes, "vision")
            self._vision = self._upload(self.root / "vision.bin", nbytes, loading)
            loading.close()
        return self._vision

    def drop_vision(self) -> None:
        if self._vision is None:
            return
        self.lib.q4_free(self._vision)
        self._vision = None

    def expert_ptr(self, offset: int):
        if not self._expert_slabs:
            return ctypes.c_void_p(int(self.experts) + int(offset))
        remain = int(offset)
        for pointer, width in self._expert_slabs:
            if remain < width:
                return ctypes.c_void_p(int(pointer) + remain)
            remain -= width
        if self._expert_tail_view is not None and remain < len(self._expert_tail):
            return ctypes.c_void_p(ctypes.addressof(self._expert_tail_view) + remain)
        message = "expert offset is past the pinned atlas"
        raise ValueError(message)

    def gather_rows(self, row_ids: list[int]) -> bytearray:
        raw = bytearray(len(row_ids) * self.ngram_stride)
        read_rows(self.ngram_fd, row_ids, memoryview(raw), self.ngram_cache, stride=self.ngram_stride)
        return raw

    def _upload(self, path: Path, nbytes: int, loading: LoadRow):
        host = bytearray(nbytes)
        fd = open_read(path)
        try:
            cursor = 0
            view = memoryview(host)
            while cursor < nbytes:
                step = min(PREAD_CHUNK, nbytes - cursor)
                blob = read_at(fd, step, cursor)
                if len(blob) != step:
                    message = f"{path.name} ended before {nbytes} bytes"
                    raise OSError(message)
                view[cursor : cursor + step] = blob
                cursor += step
                if loading.progress is not None:
                    loading.add(step)
        finally:
            os.close(fd)
        device = self.lib.q4_alloc(nbytes)
        if not device:
            message = f"device allocation for {path.name} failed"
            raise MemoryError(message)
        blob = (ctypes_buffer(host))
        check(self.lib.q4_h2d(device, blob, nbytes), "upload")
        return device

    def _register_expert_chunks(self, nbytes: int) -> None:
        self._expert_chunks = []
        step = 64 << 20
        cursor = 0
        while cursor < nbytes:
            width = min(step, nbytes - cursor)
            pointer = ctypes_offset(self.experts, cursor)
            if int(self.lib.q4_host_register(pointer, width)) != 0:
                for held in self._expert_chunks:
                    self.lib.q4_host_unregister(held)
                self._expert_chunks = []
                return
            self._expert_chunks.append(pointer)
            cursor += width

    def _pin_slabs(self, nbytes: int):
        slabs = []
        cursor = 0
        for step in (((16 << 20) // INT4_IMAGE) * INT4_IMAGE, INT4_IMAGE):
            while cursor < nbytes:
                width = min(step, nbytes - cursor)
                pointer = self.lib.q4_host_alloc(width)
                if not pointer:
                    break
                slabs.append((pointer, width))
                cursor += width
        return slabs or None

    def _read_host_slabs(self, path: Path, nbytes: int) -> None:
        fd = open_read(path)
        try:
            cursor = 0
            for pointer, width in self._expert_slabs:
                done = 0
                while done < width:
                    step = min(PREAD_CHUNK, width - done)
                    blob = read_at(fd, step, cursor)
                    if len(blob) != step:
                        message = f"{path.name} ended before {nbytes} bytes"
                        raise OSError(message)
                    dest = ctypes_offset(pointer, done)
                    ctypes_write(dest, blob)
                    done += step
                    cursor += step
            if self._expert_tail is not None:
                remain = nbytes - cursor
                blob = read_at(fd, remain, cursor)
                if len(blob) != remain:
                    message = f"{path.name} ended before {nbytes} bytes"
                    raise OSError(message)
                self._expert_tail[:] = blob
        finally:
            os.close(fd)

    def _read_host(self, path: Path, pointer, nbytes: int) -> None:
        fd = open_read(path)
        try:
            cursor = 0
            while cursor < nbytes:
                step = min(PREAD_CHUNK, nbytes - cursor)
                blob = read_at(fd, step, cursor)
                if len(blob) != step:
                    message = f"{path.name} ended before {nbytes} bytes"
                    raise OSError(message)
                dest = ctypes_offset(pointer, cursor)
                ctypes_write(dest, blob)
                cursor += step
        finally:
            os.close(fd)


def ctypes_buffer(host: bytearray):
    import ctypes

    return (ctypes.c_char * len(host)).from_buffer(host)


def ctypes_offset(pointer, offset: int):
    import ctypes

    return ctypes.c_void_p(int(pointer) + int(offset))


def ctypes_write(pointer, blob: bytes) -> None:
    import ctypes

    ctypes.memmove(pointer, blob, len(blob))
