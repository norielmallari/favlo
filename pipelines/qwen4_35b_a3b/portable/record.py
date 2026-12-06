"""Open a packed record with sequential ``pread``."""

from __future__ import annotations

import json
import os
from pathlib import Path

from favlo.memory import memory as weights
from qwen4_35b_a3b.portable.layout import advise_sequential, coalesce_rows, pread_file, pread_rows


class Record:
    """Resident weights and experts in shared memory. The n-gram file stays on SSD."""

    def __init__(self, root: Path, owner: str) -> None:
        self.root = root
        self.owner = owner
        self.manifest = json.loads((root / "manifest.json").read_text())
        resident_bytes = int(self.manifest["resident"]["bytes"])
        self.resident = self._pread(root / "resident.bin", resident_bytes)
        expert_bytes = int(self.manifest["experts"]["bytes"])
        self.experts = self._pread(root / "experts" / "images.bin", expert_bytes)
        self.ngram_fd = os.open(root / "ngram.bin", os.O_RDONLY)
        advise_sequential(self.ngram_fd)
        self.ngram_stride = int(self.manifest["ngram"]["stride"])
        self._vision = None
        self._mtp = None

    def close(self) -> None:
        os.close(self.ngram_fd)
        self.resident.release()
        self.experts.release()
        if self._vision is not None:
            self._vision.release()
        if self._mtp is not None:
            self._mtp.release()

    def gather_rows(self, row_ids: list[int]):
        runs = coalesce_rows(row_ids)
        count = sum(length for _start, length in runs)
        raw = bytearray(count * self.ngram_stride)
        pread_rows(self.ngram_fd, row_ids, memoryview(raw), stride=self.ngram_stride)
        return raw

    def vision(self):
        if self._vision is None:
            nbytes = int(self.manifest["vision"]["bytes"])
            self._vision = self._pread(self.root / "vision.bin", nbytes)
        return self._vision

    def drop_vision(self) -> None:
        if self._vision is None:
            return
        self._vision.release()
        self._vision = None

    def mtp(self):
        if self._mtp is None:
            self._mtp = self._pread(self.root / "mtp.bin", int(self.manifest["mtp"]["bytes"]))
        return self._mtp

    def _pread(self, path: Path, nbytes: int):
        handle = weights.allocate(nbytes, owner=self.owner, storage="shared")
        pread_file(path, weights.map(handle, 0, nbytes))
        return handle


def installed_record() -> Path | None:
    from favlo.registry import load_registry

    data = load_registry()
    for _folder, entry in data["models"].items():
        if entry.get("pipeline") == "qwen4_35b_a3b" and entry.get("pipeline_default") is True:
            return Path(entry["directory"])
    for _folder, entry in data["models"].items():
        if entry.get("pipeline") == "qwen4_35b_a3b":
            return Path(entry["directory"])
    return None
