# Coding agent, half cache, MTP on

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one vision coding-agent run with MTP on. It is a recorded run, not a format bound. The MTP-off table is [coding-agent-half.md](coding-agent-half.md).

## Remainder

- On an M5 Pro with 48 GB, the fp8-e20 pack with `half` keys and values and MTP on at depth 3 passed the vision coding agent at 1368.35 tok/s prefill and 28.12 tok/s decode on the thinking card, and at 558.33 tok/s prefill and 28.76 tok/s decode on the instruct card.
- A search on 7 December 2026 did not find that table.

## Predecessors

- Method. The ledger writes `ledger.py` through the coding tools, then checks the chat contract. Exit 0 requires `collect` to return 6, 0, and -6. Which tools were called is not the result.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. [A DGX Spark code run](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-in-one-click-on-a-spark-136-7-tok-s-on-math-106-5-on-code-the-full-1m-context/391154) reports 106.5 tok/s greedy code with a DFlash2 draft. [An RX 9070 XT run](https://github.com/kr4ckhe4d/local-llm-benchmarks) reports 105.8 tok/s with MTP and a 50/63 agent score. [An RTX 4060 Ti report](https://llamaperf.com/) records about 40 tok/s on a coding-agent run.
- Rate. None of them is this `half` vision table with MTP on at depth 3.

## Rule

- MTP is on at depth 3.
- The still is the first chat, `detail` `auto`, `tool_choice` `none`.
- The ledger is the next chat on that session.
- Thinking on uses the thinking card, then thinking off uses the instruct card.
- The banner prints the loaded plane.
- This table is the rows whose banner printed `kv half`, `mtp on`, `depth 3`, and `vision on`.
- A banner that prints `mtp off`, `vision off`, or another plane is a different row.
- `store` is off and `preserve-thinking` is off.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b --vision --thinking on --mtp on
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b --vision --thinking off --mtp on
```

The banner prints the loaded plane, MTP, thinking, and vision.

## Table

| Thinking | Vision | MTP | Result | Prefill | Decode |
|---|---|---|---|---|---|
| on | on | on, depth 3 | pass | 1368.35 tok/s (2162 tok in 1.58 s) | 28.12 tok/s (216 tok in 7.68 s) |
| off | on | on, depth 3 | pass | 558.33 tok/s (201 tok in 0.36 s) | 28.76 tok/s (67 tok in 2.33 s) |

## Search

- 7 December 2026.
- Queries: "1368.35 OR 28.12 OR 558.33 OR 28.76 Qwen4-35B-A3B coding vision MTP", and "Qwen4-35B-A3B vision coding agent tok/s M5 Pro half MTP depth 3".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find 1368.35, 28.12, 558.33, or 28.76 in those sources.

## Corrections

Later finds are appended here. The sections above stay as committed.
