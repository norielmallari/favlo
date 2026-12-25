"""Four-knot sampler. The last knot decodes x0 and does not step to 0."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from favlo.media_pipeline import checkpoint
from favlo.videos import encode_mp4, reported_quality, store_source
from wan22_ti2v_5b.cuda.avi import encode_avi
from wan22_ti2v_5b.cuda.dit import DiT
from wan22_ti2v_5b.cuda.schedule import (
    blend,
    image_mask,
    latent_grid,
    sigmas,
    text_mask,
    timesteps,
    token_grid,
    token_timesteps,
)
from wan22_ti2v_5b.cuda.text import TextEncoder
from wan22_ti2v_5b.cuda.vae import WanVae

LATENT_CHANNELS = 48


@dataclass
class ClipHold:
    request: object
    video_id: str
    latent: np.ndarray
    image: np.ndarray | None
    mask: np.ndarray
    text: np.ndarray
    text_valid: np.ndarray
    rng_state: dict
    step: int


class Clip:
    def __init__(self, dit: DiT, text: TextEncoder, vae: WanVae) -> None:
        self.dit = dit
        self.text = text
        self.vae = vae
        self.ready = None

    def sample(self, request, *, video_id: str, home: Path | None, videos: dict | None, hold=None, stop=None) -> dict:
        if hold is None:
            print("encode text", flush=True)
            text, text_valid = self.text.encode(request.prompt)
            if self.ready is not None:
                self.ready()
            grid = latent_grid(request.frames, request.height, request.width)
            rng = np.random.default_rng(request.seed)
            latent = rng.standard_normal((LATENT_CHANNELS, *grid)).astype(np.float32)
            image = None
            if request.image is None:
                mask = text_mask(*grid)
            else:
                image = self.vae.encode(request.image)
                mask = image_mask(*grid)
                latent = blend(latent, image, mask)
            state = ClipHold(request, video_id, latent, image, mask, text, text_valid, rng.bit_generator.state, 0)
        else:
            state = hold
            if self.ready is not None:
                self.ready()
        knots = timesteps()
        noise = sigmas()
        tokens = token_grid(state.request.frames, state.request.height, state.request.width)
        rng = np.random.default_rng()
        rng.bit_generator.state = state.rng_state
        while state.step < len(knots):
            checkpoint(stop, None, preempt=False)
            sigma = float(noise[state.step])
            print(f"knot {state.step} {knots[state.step]:.6f}", flush=True)
            image = state.image if state.image is not None else np.zeros_like(state.latent)
            state.latent = blend(state.latent, image, state.mask)
            clock = token_timesteps(state.mask, float(int(knots[state.step])))
            started = time.perf_counter()
            velocity = self.dit.velocity(state.latent, clock, state.text, state.text_valid, tokens)
            print(f"dit {time.perf_counter() - started:.3f}s", flush=True)
            last = state.step + 1 >= len(knots)
            clean = state.latent - np.float32(sigma) * velocity
            if last:
                state.latent = blend(clean, image, state.mask)
            else:
                fresh = rng.standard_normal(state.latent.shape).astype(np.float32)
                sigma_next = float(noise[state.step + 1])
                mixed = (1.0 - sigma_next) * clean + sigma_next * fresh
                state.latent = blend(mixed, image, state.mask)
            state.step += 1
            if state.step == len(knots):
                break
            state.rng_state = rng.bit_generator.state
            checkpoint(stop, state)
        print("decode", flush=True)
        started = time.perf_counter()
        frames = self.vae.decode(state.latent.astype(np.float32))
        print(f"decode {time.perf_counter() - started:.3f}s", flush=True)
        rgb = np.clip((frames + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
        quality = reported_quality(state.request.quality)
        source = store_source(state.video_id, encode_avi(rgb), home=home)
        encode_mp4(source, quality)
        job = {
            "id": state.video_id,
            "status": "completed",
            "size": state.request.size,
            "seconds": state.request.seconds,
            "progress": 1,
        }
        if isinstance(videos, dict):
            videos[state.video_id] = job
        return job
