"""Open a packed record with sequential ``pread``."""

from __future__ import annotations

import json
import os
from pathlib import Path

from favlo.memory import memory as weights
from qwen4_35b_a3b.portable.codec import ngram_kind
from qwen4_35b_a3b.portable.layout import advise_random, coalesce_rows, pread_file, pread_rows
from qwen4_35b_a3b.portable.progress import LoadRow


class Record:
    """Resident weights and experts in shared memory. The n-gram file stays on SSD."""

    def __init__(self, root: Path, owner: str, console=None) -> None:
        self.root = root
        self.owner = owner
        self.console = console
        self.manifest = json.loads((root / "manifest.json").read_text())
        resident_bytes = int(self.manifest["resident"]["bytes"])
        expert_bytes = int(self.manifest["experts"]["bytes"])
        detail = getattr(console, "load_detail", "") if console is not None else ""
        loading = LoadRow(console, resident_bytes + expert_bytes, detail or root.name)
        self.resident = self._pread(root / "resident.bin", resident_bytes, loading)
        self.experts = self._pread(root / "experts" / "images.bin", expert_bytes, loading)
        loading.close()
        self.ngram_fd = os.open(root / "ngram.bin", os.O_RDONLY)
        advise_random(self.ngram_fd)
        try:
            self.ngram_stride = int(self.manifest["ngram"]["stride"])
            self.ngram_kind = ngram_kind(self.ngram_stride)
            rows = int(self.manifest["ngram"]["rows"])
            stored = os.fstat(self.ngram_fd).st_size
            if stored != rows * self.ngram_stride:
                message = "ngram.bin size does not match the manifest stride"
                raise ValueError(message)
        except Exception:
            os.close(self.ngram_fd)
            raise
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
            loading = LoadRow(self.console, nbytes, "vision")
            self._vision = self._pread(self.root / "vision.bin", nbytes, loading)
            loading.close()
        return self._vision

    def reload_experts(self) -> None:
        """Pread ``experts/images.bin`` after a layer rewrite."""
        nbytes = int(self.manifest["experts"]["bytes"])
        loading = LoadRow(self.console, nbytes, "experts")
        fresh = self._pread(self.root / "experts" / "images.bin", nbytes, loading)
        loading.close()
        self.experts.release()
        self.experts = fresh

    def drop_vision(self) -> None:
        if self._vision is None:
            return
        self._vision.release()
        self._vision = None

    def mtp(self):
        if self._mtp is None:
            nbytes = int(self.manifest["mtp"]["bytes"])
            loading = LoadRow(self.console, nbytes, "mtp")
            self._mtp = self._pread(self.root / "mtp.bin", nbytes, loading)
            loading.close()
        return self._mtp

    def _pread(self, path: Path, nbytes: int, loading: LoadRow):
        handle = weights.allocate(nbytes, owner=self.owner, storage="shared")
        report = loading.add if loading.progress is not None else None
        pread_file(path, weights.map(handle, 0, nbytes), on_chunk=report)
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
