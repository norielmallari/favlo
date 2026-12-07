# Coding agent, half cache, text

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one coding-agent run with the still omitted. It is a recorded run, not a format bound.

## Remainder

- On an M5 Pro with 48 GB, the fp8-e20 pack with `half` keys and values and MTP off passed the text coding agent on the thinking card at 892.31 tok/s prefill and 37.18 tok/s decode.
- The prefill sum is 2552 tokens in 2.86 s. The decode sum is 738 tokens in 19.85 s. The last prompt was 3125 tokens.
- A search on 7 December 2026 did not find that table.

## Predecessors

- Method. The ledger writes `ledger.py` through the coding tools, then checks the chat contract. Exit 0 requires `collect` to return 6, 0, and -6. Which tools were called is not the result.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. [An MLX 4-bit text run on an M5 Pro with 64 GB](https://huggingface.co/datasets/pratikgx/qwen4-35b-a3b-m5-pro-mac-mini-bench) reports 1603 tok/s prefill and 69.8 tok/s decode at 512 tokens, and 1902 tok/s prefill and 61.8 tok/s decode at 32K, with 256 generated tokens.
- Rate. [An oMLX oQ4e row on an M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/siwgiz40) reports 2996 tok/s prefill and 54.4 tok/s generation at 32k, with MTP on.
- Rate. None of them is this `half` text table with MTP off.

## Rule

- MTP is off.
- The still is omitted.
- Thinking on uses the thinking card.
- The banner prints the loaded plane.
- This table is the row whose banner printed `kv half`, `mtp off`, `thinking on`, and `vision off`.
- A banner that prints `vision on` is a different row.
- `store` is off and `preserve-thinking` is off.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b --thinking on
```

The banner prints the loaded plane, MTP, thinking, and vision.

## Table

The packed folder is `<snapshot>-fp8-e20`. Language projections are fp8. Of the routed experts, including the MTP block, 2099 are fp8 and 8397 are fp4. Keys and values are `half`.

| Thinking | Vision | Result | Prefill | Decode |
|---|---|---|---|---|
| on | off | pass | 892.31 tok/s (2552 tok in 2.86 s) | 37.18 tok/s (738 tok in 19.85 s) |

## Search

- 7 December 2026.
- Query: "892.31 OR 37.18 Qwen4-35B-A3B prefill tok/s coding agent M5 Pro".
- The predecessors in this note are the overlaps that query returned.
- The search did not find 892.31 or 37.18 in those sources.

## Corrections

Later finds are appended here. The sections above stay as committed.
