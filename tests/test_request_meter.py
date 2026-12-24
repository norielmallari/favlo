"""The response usage carries the disk load and the vision notes."""

from harness.file_session import parse_requests
from harness.turn_usage import usage_log

from favlo.request_meter import apply_usage, finish, observe_line, reset
from favlo.responses import usage_object


def test_an_unarmed_meter_leaves_usage_unchanged() -> None:
    usage = usage_object(4, 1, 0, 0)
    assert "prefix_load_tokens" not in usage["input_tokens_details"]
    assert "vision" not in usage


def test_a_request_reports_the_disk_load_and_the_vision_notes() -> None:
    reset()
    try:
        observe_line("prefix load 120 tokens")
        observe_line("prefix load 120 tokens")
        observe_line("vision patches 256")
        observe_line("vision merged 256")
        usage = usage_object(300, 8, 120, 0)
    finally:
        finish()
    assert usage["input_tokens_details"]["prefix_load_tokens"] == 120
    assert usage["vision"] == [
        {"kind": "patches", "count": 256},
        {"kind": "merged", "count": 256},
    ]


def test_usage_log_parses_as_a_disk_load() -> None:
    record = {
        "prompt_tokens": 300,
        "cached_tokens": 120,
        "prefix_load_tokens": 120,
        "vision": [{"kind": "patches", "count": 256}],
        "timings": {
            "prompt_n": 180,
            "prompt_per_second": 90.0,
            "predicted_n": 8,
            "predicted_per_second": 4.0,
        },
    }
    parsed = parse_requests(usage_log([record]))
    assert len(parsed) == 1
    assert parsed[0].prompt_tokens == 300
    assert parsed[0].prefix_load == 120
    assert parsed[0].prefix_hit == 120
    assert parsed[0].decode_tokens == 8


def test_apply_usage_is_a_no_op_until_reset() -> None:
    usage = {"input_tokens_details": {"cached_tokens": 1}}
    apply_usage(usage)
    assert "prefix_load_tokens" not in usage["input_tokens_details"]


def test_a_host_note_is_recorded_once() -> None:
    import io

    from favlo.console import Console

    reset()
    ui = Console("json", pipeline="favlo", stream=io.StringIO(), start_thread=True)
    try:
        ui.note("vision", kind="cache", count=180)
        ui.note("cache", hit=0)
        ui.flush()
        usage = usage_object(218, 4, 0, 0)
    finally:
        ui.close()
        finish()
    assert usage["vision"] == [{"kind": "cache", "count": 180}]
