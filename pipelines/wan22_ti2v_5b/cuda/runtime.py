"""CUDA runtime. Windows loads this package. The forward stays on the int8 DiT record."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from favlo.media_memory import open_gate
from favlo.media_pipeline import MediaCall, MediaPaused, MediaPipeline, MediaTool
from favlo.pipeline import Runtime
from wan22_ti2v_5b.cuda.clip import Clip, ClipHold
from wan22_ti2v_5b.cuda.dit import DiT
from wan22_ti2v_5b.cuda.layout import BUDGET, fits, opening_bytes
from wan22_ti2v_5b.cuda.quantize import umt5_dir
from wan22_ti2v_5b.cuda.request import VideoRequest, list_resolutions, parse_request, video_modes
from wan22_ti2v_5b.cuda.text import TextEncoder
from wan22_ti2v_5b.cuda.vae import WanVae

_TOOLS = (
    (
        "generate_video_t2v",
        "MP4 from text when the user asked for video or motion, not a still.",
        False,
    ),
    (
        "generate_video_i2v",
        "MP4 from a still when the user asked for video or motion, not a still.",
        True,
    ),
)


class CudaRuntime(Runtime):
    def __init__(self, path: Path, owner: str, umt5: Path, vae_path: Path) -> None:
        self.path = path
        self._owner = owner
        self._umt5 = umt5
        self._vae_path = vae_path
        self._closed = True
        self.dit: DiT | None = None
        self.text: TextEncoder | None = None
        self.vae: WanVae | None = None
        self.clip: Clip | None = None

    def ensure_open(self, request: VideoRequest) -> None:
        need = opening_bytes(request.frames, request.height, request.width)
        if need > BUDGET:
            message = (
                f"{request.frames} frames at {request.width}x{request.height} "
                f"exceeds the 6 GiB opening ({need} bytes)"
            )
            raise RuntimeError(message)
        open_gate(need, detail=f"{request.frames} frames at {request.width}x{request.height}")
        if not self.path.is_dir():
            message = f"int8 record is missing: {self.path}"
            raise FileNotFoundError(message)
        if self._closed:
            self._bind()

    def _bind(self) -> None:
        from wan22_ti2v_5b.cuda import engine

        engine.library()
        self.text = TextEncoder(self._umt5)
        self.vae = WanVae(self._vae_path)
        self.dit = None
        self.clip = Clip(self.dit, self.text, self.vae)
        self.clip.ready = self._ready_dit
        self._closed = False

    def _ready_dit(self) -> None:
        if self.dit is not None:
            return
        self.text = None
        if self.clip is not None:
            self.clip.text = None
        from wan22_ti2v_5b.cuda import ops

        ops.release()
        self.dit = DiT(self.path)
        if self.clip is not None:
            self.clip.dit = self.dit

    def close(self) -> None:
        from wan22_ti2v_5b.cuda import engine

        if self.vae is not None:
            self.vae.close()
        self.dit = None
        self.text = None
        self.vae = None
        self.clip = None
        from wan22_ti2v_5b.cuda import ops

        ops.release()
        engine.close()
        self._closed = True


class Pipeline(MediaPipeline):
    kind = "video"
    id_prefix = "video_"
    object_name = "video"
    table_name = "videos"
    id_hex = 4

    def parse(self, body: dict) -> VideoRequest:
        return parse_request(body)

    def describe(self, request: VideoRequest) -> dict:
        return {
            "prompt": request.prompt,
            "seconds": request.seconds,
            "size": request.size,
            "frames": request.frames,
            "quality": request.quality,
        }

    def generate(self, runtime, request, hold, job, stop, call: MediaCall):
        if not fits(request.frames, request.height, request.width):
            message = f"{request.frames} frames at {request.size} exceeds the 6 GiB opening"
            raise RuntimeError(message)
        kept = hold if isinstance(hold, ClipHold) else None
        try:
            result = runtime.clip.sample(
                request,
                video_id=job["id"],
                home=call.home,
                videos=call.table,
                hold=kept,
                stop=stop,
            )
        except MediaPaused as paused:
            if isinstance(paused.hold, ClipHold):
                job["progress"] = min(99, int(100 * paused.hold.step / 4))
                job["size"] = request.size
                job["seconds"] = request.seconds
            raise
        job["progress"] = 100
        job["size"] = request.size
        job["seconds"] = request.seconds
        return result

    def pack(self, runtime, request, result, job, home, table, call):
        del runtime, request, job, home, table, call
        if isinstance(result, dict) and result.get("status") == "completed":
            result["progress"] = 100
        if isinstance(result, dict):
            return result
        return None

    def main(self, argv: Sequence[str]) -> int:
        from wan22_ti2v_5b.cuda.commands import main as cli_main

        return int(cli_main(argv))

    def open_runtime(self, path: Path, **kwargs: Any) -> CudaRuntime:
        from favlo.pipelines import bind_open_runtime

        return bind_open_runtime(_open, path, **kwargs)

    def mcp_tools(self) -> Sequence[MediaTool]:
        rows = []
        for name, description, still in _TOOLS:
            properties: dict[str, Any] = {
                "prompt": {"type": "string", "description": "Motion prompt."},
                "size": {"type": "string", "description": "Required WIDTHxHEIGHT."},
                "duration": {"type": "number", "description": "Length in seconds."},
                "seed": {"type": "integer", "description": "Omit for random."},
                "quality": {"type": "string", "description": "auto, low, medium, high, xhigh, max."},
                "steps": {"type": "integer", "description": "Euler 0 or 4."},
            }
            required = ["prompt", "size"]
            if still:
                properties["image"] = {"description": "image_ id, PNG, file://, or name."}
                required.append("image")
            rows.append(
                MediaTool(
                    name=name,
                    description=description,
                    parameters={"type": "object", "properties": properties, "required": required},
                    handler="handle_video",
                    result="video",
                    task=True,
                )
            )
        return rows


def _open(path: Path, **kwargs: Any) -> CudaRuntime:
    owner = kwargs.get("owner")
    if not isinstance(owner, str) or not owner:
        owner = f"wan22_ti2v_5b:{id(path)}"
    record = Path(path)
    manifest = json.loads((record / "manifest.json").read_text(encoding="utf-8"))
    parts = kwargs.get("parts") if isinstance(kwargs.get("parts"), dict) else {}
    umt5 = Path(parts["umt5"]) if parts.get("umt5") else umt5_dir()
    umt5_manifest = umt5 / "manifest.json"
    if not umt5_manifest.is_file():
        message = f"umT5 int8 pack is missing: {umt5}"
        raise FileNotFoundError(message)
    packed = json.loads(umt5_manifest.read_text(encoding="utf-8"))
    if packed.get("weight") != "int8":
        message = "umT5 pack is not int8"
        raise RuntimeError(message)
    vae = Path(str(manifest["vae"]))
    return CudaRuntime(record, owner, umt5, vae)


pipeline = Pipeline()


__all__ = [
    "pipeline",
    "list_resolutions",
    "video_modes",
]
