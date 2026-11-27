"""Shader checks run on every pytest. Set ZIMAGE_SMOKE=1 to generate the recorded images."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTE = ROOT / "docs" / "z_image_turbo" / "smoke.json"
PROMPT = "a red cube on a white table"
SEED = 0
SIZES = ((512, 512), (1024, 1024))
_PIPELINE = "z_image_turbo"


def _installed_record() -> Path | None:
    from favlo.registry import choose_complete

    try:
        path, _selection = choose_complete(
            model=None, record=None, pipeline=_PIPELINE
        )
    except LookupError:
        return None
    if not (path / "manifest.json").is_file():
        return None
    return path


def test_kernels() -> None:
    from z_image_turbo.portable.commands import kernels

    assert kernels() == 0


@pytest.mark.skipif(
    os.environ.get("ZIMAGE_SMOKE") != "1",
    reason="set ZIMAGE_SMOKE=1 to generate",
)
def test_generate_matches_the_recorded_latent() -> None:
    record = _installed_record()
    if record is None:
        pytest.skip("packed record is not present")
    from z_image_turbo.metal41.runtime import Runtime

    runtime = Runtime(record)
    digests: dict[tuple[int, int], str] = {}
    try:
        for width, height in SIZES:
            _png, digest, timing = runtime.generate(PROMPT, width, height, 8, SEED)
            assert timing["steps"]
            assert len(digest) == hashlib.sha256().digest_size * 2
            digests[(width, height)] = digest
    finally:
        runtime.close()
    picture = digests[(512, 512)]
    if not NOTE.is_file():
        NOTE.write_text(
            json.dumps(
                {
                    "prompt": PROMPT,
                    "seed": SEED,
                    "width": 512,
                    "height": 512,
                    "latent_sha256": picture,
                    "sizes": [
                        {
                            "width": width,
                            "height": height,
                            "latent_sha256": digests[(width, height)],
                        }
                        for width, height in SIZES
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return
    stored = json.loads(NOTE.read_text(encoding="utf-8"))
    assert stored["width"] == 512
    assert stored["height"] == 512
    assert stored["latent_sha256"] == picture
    recorded = [(int(item["width"]), int(item["height"])) for item in stored["sizes"]]
    assert recorded == list(SIZES)
    for width, height in SIZES:
        match = next(item for item in stored["sizes"] if int(item["width"]) == width)
        assert int(match["height"]) == height
        assert match["latent_sha256"] == digests[(width, height)]


HORSE = ROOT / "tests" / "assets" / "favlo-horse.png"
HORSE_PROMPT = (
    "A real tan horse galloping toward the left, dark brown mane and tail, "
    "four legs in a running stride, pale coat, white studio background, "
    "soft gray shadow on the ground, photograph, natural daylight."
)


@pytest.mark.skipif(
    os.environ.get("ZIMAGE_IMG2IMG") != "1",
    reason="set ZIMAGE_IMG2IMG=1 to restyle the horse",
)
def test_img2img_horse() -> None:
    record = _installed_record()
    if record is None:
        pytest.skip("packed record is not present")
    from z_image_turbo.metal41.png import decode_png, encode_png
    from z_image_turbo.metal41.runtime import Runtime

    source = decode_png(HORSE.read_bytes())
    runtime = Runtime(record)
    try:
        pixels, digest, timing = runtime.generate(
            HORSE_PROMPT,
            int(source.shape[1]),
            int(source.shape[0]),
            8,
            SEED,
            image=source,
            strength=0.75,
        )
    finally:
        runtime.close()
    assert pixels.shape == source.shape
    assert pixels.dtype == source.dtype
    assert digest
    assert timing["steps"]
    assert not np.array_equal(pixels, source)
    from favlo.logs import artifacts_dir

    out = artifacts_dir() / "z-image-turbo-horse.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(encode_png(pixels, "high"))
    print(f"img2img {out} steps {len(timing['steps'])} total {timing['total']:.2f}s", flush=True)
