"""CLI for the Qwen4-35B-A3B pack."""

from __future__ import annotations

import argparse
from pathlib import Path

from favlo.registry import load_registry, resolve, stored_directory
from qwen4_35b_a3b.portable.quantize import PIPELINE, default_output, quantize, rewrite_ngram


def main(argv: list[str]) -> int:
    from favlo.host import select_device

    if select_device(("metal41", "cuda")) == "cuda":
        from qwen4_35b_a3b.cuda.commands import main as cuda_main

        return cuda_main(argv)
    parser = argparse.ArgumentParser(prog="favlo --qwen4_35b_a3b")
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("quantize")
    pack.add_argument("--src", type=Path, required=True)
    pack.add_argument("--output", type=Path)
    pack.add_argument("--expert-fp8", type=int, default=20)
    pack.add_argument("--promote", choices=("error", "firing"), default="error")
    pack.add_argument("--firing", type=Path)
    pack.add_argument("--alias", default=None)
    rewrite = sub.add_parser("rewrite-ngram")
    rewrite.add_argument("--src", type=Path, required=True)
    rewrite.add_argument("--output", type=Path, required=True)
    models = sub.add_parser("models")
    models_sub = models.add_subparsers(dest="models_command", required=True)
    turns = models_sub.add_parser("foem-turns")
    turns.add_argument("count", type=int)
    replay = models_sub.add_parser("foem-replay")
    replay.add_argument("count", type=int)
    foem = sub.add_parser("foem")
    foem.add_argument("model")
    foem.add_argument("--src", type=Path)
    foem.add_argument("--turns", type=int)
    args = parser.parse_args(argv)
    if args.command == "rewrite-ngram":
        rewrite_ngram(args.src, args.output)
        print(args.output, flush=True)
        return 0
    if args.command == "quantize":
        output = args.output or default_output(args.src, args.expert_fp8)
        quantize(
            args.src,
            output,
            expert_fp8=args.expert_fp8,
            promote=args.promote,
            firing=args.firing,
            alias=args.alias or PIPELINE,
        )
        print(output, flush=True)
        return 0
    if args.command == "models" and args.models_command == "foem-turns":
        from qwen4_35b_a3b.portable.turns import set_foem_turns

        print(set_foem_turns(args.count), flush=True)
        return 0
    if args.command == "models" and args.models_command == "foem-replay":
        from qwen4_35b_a3b.portable.turns import set_foem_replay

        print(set_foem_replay(args.count), flush=True)
        return 0
    if args.command == "foem":
        _foem(args.model, args.src, args.turns)
        return 0
    return 2


def _foem(model: str, src: Path | None, turns: int | None) -> None:
    from qwen4_35b_a3b.portable.calibrate import rewrite_fp4
    from qwen4_35b_a3b.portable.turns import drop_prefixes

    record, folder, stored = _pack(model)
    source = src.expanduser() if src is not None else stored
    if source is None or not source.is_dir():
        message = "foem needs the BF16 snapshot from the registry source or --src"
        raise FileNotFoundError(message)
    if turns is not None and turns < 1:
        message = "foem --turns must be at least 1"
        raise ValueError(message)
    drop_prefixes(record)
    rewrite_fp4(record, source, folder, replay=turns)
    drop_prefixes(record)
    print(record, flush=True)


def _pack(model: str) -> tuple[Path, str, Path | None]:
    data = load_registry()
    try:
        selection = resolve(model)
        folder = selection.folder
        record = selection.path
    except LookupError:
        named = Path(model).expanduser()
        if named.is_dir() and (named / "manifest.json").is_file():
            record = named.resolve()
            folder = record.name
        elif model in data["models"]:
            folder = model
            record = stored_directory(data["models"][folder], folder)
        else:
            raise
    row = data["models"].get(folder) or {}
    source = row.get("source")
    stored = Path(source).expanduser() if isinstance(source, str) and source else None
    return record, folder, stored
