"""Commands for ``favlo --wan22_ti2v_5b`` on CUDA."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from wan22_ti2v_5b.cuda.layout import BUDGET, dit_bytes, longest, opening_bytes, umt5_bytes

PIPELINE = "wan22_ti2v_5b"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=f"favlo --{PIPELINE}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="print the 6 GiB openings")
    sub.add_parser("kernels", help="compile the CUDA step and run its checks")
    setup = sub.add_parser("setup", help="use the local VAE checkpoint")
    setup.add_argument("--weights", type=Path, default=None)
    umt5 = sub.add_parser("umt5", help="pack the umT5 encoder as int8")
    umt5_sub = umt5.add_subparsers(dest="umt5_command", required=True)
    umt5_sub.add_parser("setup", help="confirm the local encoder")
    umt5_quant = umt5_sub.add_parser("quantize", help="pack int8")
    umt5_quant.add_argument("--format", default="wan")
    umt5_quant.add_argument("--src", type=Path, default=None)
    quant = sub.add_parser("quantize", help="pack a local DiT checkpoint as int8")
    quant.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "plan":
            _plan()
            return 0
        if args.command == "kernels":
            from wan22_ti2v_5b.cuda.checks import run_kernels

            run_kernels()
            return 0
        if args.command == "setup":
            return _setup(args.weights)
        if args.command == "umt5":
            return _umt5(args)
        if args.command == "quantize":
            return _quantize(args.weights)
    except (OSError, RuntimeError, ValueError, FileNotFoundError, KeyError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    return 2


def _plan() -> None:
    print(f"budget {BUDGET}")
    print(f"dit {dit_bytes()}")
    print(f"umt5 {umt5_bytes()}")
    for height, width in ((704, 1280), (480, 832), (320, 576)):
        frames, _time = longest(height, width)
        print(f"clip {width}x{height} frames {frames} bytes {opening_bytes(frames, height, width)}")


def _umt5_root(weights: Path | None) -> Path:
    if weights is not None:
        return weights if weights.is_dir() else weights.parent
    from favlo.registry import load_registry, models_dir

    from wan22_ti2v_5b.cuda.quantize import pack_dir

    data = load_registry()
    entry = data.get("models", {}).get(pack_dir().name)
    source = entry.get("source") if isinstance(entry, dict) else None
    if isinstance(source, str) and source:
        path = Path(source)
        root = path if path.is_dir() else path.parent
        if (root / "models_t5_umt5-xxl-enc-bf16.pth").is_file():
            return root
    local = models_dir() / "Wan-AI" / "Wan2.2-TI2V-5B"
    if (local / "models_t5_umt5-xxl-enc-bf16.pth").is_file():
        return local
    message = "pass --src with the umT5 encoder directory"
    raise FileNotFoundError(message)


def _snapshot(weights: Path | None) -> Path:
    if weights is not None:
        return weights if weights.is_dir() else weights.parent
    from favlo.registry import models_dir

    local = models_dir() / "Wan-AI" / "Wan2.2-TI2V-5B"
    if (local / "Wan2.2_VAE.pth").is_file():
        return local
    message = "pass --weights with the DiT checkpoint directory"
    raise FileNotFoundError(message)


def _setup(weights: Path | None) -> int:
    root = _snapshot(weights)
    vae = root / "Wan2.2_VAE.pth"
    if not vae.is_file():
        message = f"VAE checkpoint is missing: {vae}"
        raise FileNotFoundError(message)
    print(vae, flush=True)
    return 0


def _umt5(args: argparse.Namespace) -> int:
    root = _umt5_root(args.src)
    encoder = root / "models_t5_umt5-xxl-enc-bf16.pth"
    tokenizer = root / "google" / "umt5-xxl"
    if args.umt5_command == "setup":
        if not encoder.is_file():
            message = f"umT5 encoder is missing: {encoder}"
            raise FileNotFoundError(message)
        print(encoder, flush=True)
        return 0
    from wan22_ti2v_5b.cuda.quantize import quantize_umt5

    quantize_umt5(encoder, tokenizer)
    return 0


def _quantize(weights: Path) -> int:
    from favlo.registry import models_dir
    from wan22_ti2v_5b.cuda.quantize import pack_dir, quantize_dit, umt5_dir

    root = weights if weights.is_dir() else weights.parent
    vae = root / "Wan2.2_VAE.pth"
    if not vae.is_file():
        vae = models_dir() / "Wan-AI" / "Wan2.2-TI2V-5B" / "Wan2.2_VAE.pth"
    if not (umt5_dir() / "manifest.json").is_file():
        message = "umT5 int8 pack is missing"
        raise FileNotFoundError(message)
    quantize_dit(root, vae)
    print(pack_dir(), flush=True)
    return 0
