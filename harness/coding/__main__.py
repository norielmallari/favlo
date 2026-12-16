"""Production readiness for one language pipeline.

The model id is the pipeline name. ``--thinking on`` is the default and sets
``reasoning.effort`` to ``medium``. ``--thinking off`` sets it to ``none``.
Sampling stays on the selected model id. ``--mtp``
sends the draft flag. Omitted, that flag is off. The default matrix does not
pass ``--mtp``. ``--mtp-depth`` is the draft
length, three when omitted. ``--vision`` is off unless set. When it is set,
the first chat is the horse still. ``--video`` is off unless set and is not
part of the default matrix. When it is set, the first chat is the horse clip.
A cached still or clip is read from disk. A later
request must reuse that result.
After the ledger, that same still is sent again.
Each model call prints the reasoning and the reply as the tokens arrive, then
the tool calls when that call ends. The framework runs the coding tools.
After the ledger, the same listener runs the chat contract.
Exit 0 means ``ledger.py`` ``collect`` returns 6, 0, and -6, and every
contract check held. After that, two raw Responses calls with thinking off,
stream on and stream off, must hold. A stream error fails the run. Which
tools the model called is not part of that result. A later request must
load a stored prefix. A cache miss after the first request fails the run.
With ``--thinking on``, every model call returns reasoning as more than one
delta. A tool call that skips the trace fails the run. A single final
reasoning blob fails the run. A prefix reload is
``python -m harness.prefix``.
Each request's server prefill and decode lines are the thinking series. The
harness reuses ``127.0.0.1:8129``.

The default matrix, one cell at a time, crosses vision, thinking, and
preserve-thinking, with store off. Store is one extra cell: vision on,
thinking off, and preserve-thinking off.

    uv run python -m harness.coding --model example-model --thinking off --store off --preserve-thinking off
    uv run python -m harness.coding --model example-model --vision --thinking on --store off --preserve-thinking on
    uv run python -m harness.coding --model example-model --vision --thinking off --store on --preserve-thinking off
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from harness.benchmarks.serve import Request, Server, listed_kv
from harness.coding.compliance import run_contract, run_raw_responses
from harness.coding.grade import grade
from harness.coding.loop import (
    ledger_log,
    prefix_problems,
    reset_coding_prefix,
    run_session,
    scores_prefix,
)
from harness.file_session import format_request, format_summary, parse_requests, printed_requests
from harness.image_attachment import HORSE, HORSE_CLIP
from harness.turn_usage import usage_log

_ROOT = Path(__file__).resolve().parents[2]


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Grade a Python file written through serve.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mtp", choices=("on", "off"), default="off")
    parser.add_argument("--mtp-depth", type=int, default=3)
    parser.add_argument("--max-memory", default=None, help="serve memory cap, such as 16GiB")
    parser.add_argument(
        "--vision",
        action="store_true",
        help="send the horse still as the first chat",
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="send the horse clip as the first chat; not a matrix axis",
    )
    parser.add_argument("--thinking", choices=("on", "off"), default="on")
    parser.add_argument(
        "--preserve-thinking",
        choices=("on", "off"),
        default="off",
        help="send preserve_thinking for the ledger",
    )
    parser.add_argument(
        "--store",
        choices=("on", "off"),
        default="off",
        help="one store value for the ledger and the contract",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = argument_parser()
    args = parser.parse_args(argv)
    if args.mtp_depth < 1:
        parser.error("--mtp-depth must be a positive integer")
    if args.vision and args.video:
        parser.error("--vision and --video are separate cells")
    stem = args.model.partition(":")[0]
    from favlo.logs import artifacts_dir

    workspace = artifacts_dir() / "coding" / stem
    if workspace.exists():
        for child in sorted(workspace.rglob("*"), reverse=True):
            if child.is_file() or child.is_symlink():
                child.unlink()
            elif child.is_dir():
                child.rmdir()
    workspace.mkdir(parents=True, exist_ok=True)
    vision: bytes | None = None
    if args.vision:
        if not HORSE.is_file():
            print(f"missing {HORSE.as_posix()}", flush=True)
            return 1
        vision = HORSE.read_bytes()
    video: bytes | None = None
    if args.video:
        if not HORSE_CLIP.is_file():
            print(f"missing {HORSE_CLIP.as_posix()}", flush=True)
            return 1
        video = HORSE_CLIP.read_bytes()
    server = Server(args.max_memory, pipeline=stem)
    records: list[dict[str, object]] = []
    try:
        from favlo.auto_route import PUBLIC_ID, auto_map

        server.start()
        listed = args.model
        if stem == PUBLIC_ID:
            mapping = auto_map()
            coding = mapping.get("coding") if mapping else None
            if not isinstance(coding, str):
                print("auto is not configured", flush=True)
                return 1
            listed = coding
        vision_flag = "on" if args.vision else "off"
        video_flag = "on" if args.video else "off"
        store = args.store == "on"
        if vision is not None or video is not None:
            from favlo.smoke_lock import unload_model

            unload_model()
        preserve = args.preserve_thinking == "on"
        reset_coding_prefix()
        print(
            f"kv {listed_kv(server.port, listed)} mtp {args.mtp} depth {args.mtp_depth} "
            f"thinking {args.thinking} vision {vision_flag} video {video_flag} store {args.store} "
            f"preserve {args.preserve_thinking}",
            flush=True,
        )
        _, problems, records = run_session(
            server,
            stem,
            Request(enable_thinking=args.thinking == "on"),
            workspace,
            mtp=args.mtp == "on",
            mtp_depth=args.mtp_depth,
            vision=vision,
            video=video,
            store=store,
            preserve_thinking=preserve,
        )
        requests = _print_rates(records)
        if scores_prefix(stem):
            problems.extend(prefix_problems(requests, preserve_thinking=preserve))
        base_url = f"http://127.0.0.1:{server.port}/v1"
        problems.extend(asyncio.run(run_contract(base_url, stem, store=store)))
        if not problems:
            problems.extend(run_raw_responses(base_url, args.model))
        result = grade(workspace)
    finally:
        server.stop()
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    if result.returncode != 0:
        return result.returncode
    if problems:
        for note in problems:
            print(note, flush=True)
        return 1
    print("passed")
    return 0


def _print_rates(records: list[dict[str, object]]):
    """Print each turn from the usage the listener returned."""
    requests = printed_requests(parse_requests(ledger_log(usage_log(records))))
    for index, request in enumerate(requests, start=1):
        print(format_request(index, request), flush=True)
    print(format_summary(requests, 0), flush=True)
    return requests


if __name__ == "__main__":
    raise SystemExit(main())
