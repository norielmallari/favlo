"""CLI for the Qwen4-35B-A3B pack."""

from __future__ import annotations

import argparse
from pathlib import Path

from qwen4_35b_a3b.portable.quantize import PIPELINE, default_output, quantize


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="favlo --qwen4_35b_a3b")
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("quantize")
    pack.add_argument("--src", type=Path, required=True)
    pack.add_argument("--output", type=Path)
    pack.add_argument("--expert-fp8", type=int, default=20)
    pack.add_argument("--promote", choices=("error", "firing"), default="error")
    pack.add_argument("--firing", type=Path)
    pack.add_argument("--fp4", choices=("nearest", "gptq-foem"), default="nearest")
    pack.add_argument("--alias", default=None)
    args = parser.parse_args(argv)
    if args.command == "quantize":
        output = args.output or default_output(args.src, args.expert_fp8)
        quantize(
            args.src,
            output,
            expert_fp8=args.expert_fp8,
            promote=args.promote,
            firing=args.firing,
            fp4=args.fp4,
            alias=args.alias or PIPELINE,
        )
        print(output, flush=True)
        return 0
    return 2
