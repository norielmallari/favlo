"""CLI for the Qwen4-35B-A3B CUDA pack."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from favlo.registry import models_dir
from qwen4_35b_a3b.cuda.convert import default_output, download, quantize
from qwen4_35b_a3b.cuda.engine import compile_engine
from qwen4_35b_a3b.cuda.layout import PIPELINE, REPO, STEM


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="favlo --qwen4_35b_a3b")
    sub = parser.add_subparsers(dest="command", required=True)
    pull = sub.add_parser("download")
    pull.add_argument("--repo", default=REPO)
    pack = sub.add_parser("quantize")
    pack.add_argument("--src", type=Path, required=True)
    pack.add_argument("--output", type=Path)
    pack.add_argument("--alias", default=PIPELINE)
    setup = sub.add_parser("setup")
    setup.add_argument("--repo", default=REPO)
    setup.add_argument("--keep-bf16", action="store_true")
    sub.add_parser("kernels")
    args = parser.parse_args(argv)
    if args.command == "download":
        dest = models_dir() / f"{STEM}-bf16"
        print(download(args.repo, dest), flush=True)
        return 0
    if args.command == "quantize":
        output = args.output or default_output()
        print(quantize(args.src, output, alias=args.alias), flush=True)
        return 0
    if args.command == "setup":
        source = models_dir() / f"{STEM}-bf16"
        download(args.repo, source)
        packed = quantize(source, default_output(), alias=PIPELINE)
        if not args.keep_bf16:
            shutil.rmtree(source, ignore_errors=True)
        print(packed, flush=True)
        return 0
    if args.command == "kernels":
        print(compile_engine(), flush=True)
        return 0
    return 2
