# Coding agent, half cache

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one coding-agent run. It is a recorded run, not a format bound.

## Remainder

- On an M5 Pro with 48 GB, the fp8-e20 pack with `half` keys and values and MTP off passed the vision coding agent on the thinking card at 1149.66 tok/s prefill and 42.73 tok/s decode.
- A search on 7 December 2026 did not find that table.

## Predecessors

- Method. The ledger writes `ledger.py` through the coding tools, then checks the chat contract. Exit 0 requires `collect` to return 6, 0, and -6. Which tools were called is not the result.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. [A llama.cpp Metal row on an M5 with 32 GB](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/44) reports about 293 tok/s prefill at 10.2K tokens and about 31 tok/s settled decode for UD-IQ4_XS with q8_0 keys and values.
- Rate. [A llama.cpp Metal row on an M5 with 24 GB](https://github.com/ggml-org/llama.cpp/discussions/33832) reports about 40 tok/s decode and about 495 tok/s prefill at 2K for UD-IQ2_M with MTP depth 1 and q4_0 keys and values.
- Rate. [An oMLX row on an M5 Ultra](https://github.com/LazyLocalLLM/m5-ultra-512-benchmarks) reports 252.7 tok/s greedy decode and 10389.5 tok/s prefill on a 32K prompt for oQ4e with MTP on.
- Rate. None of them is this `half` vision table with MTP off.

## Rule

- MTP is off.
- The still is the first chat, `detail` `auto`, `tool_choice` `none`.
- The ledger is the next chat on that session.
- Thinking on uses the thinking card.
- The banner prints the loaded plane.
- This table is the row whose banner printed `kv half`, `mtp off`, `thinking on`, and `vision on`.
- A banner that prints `vision off` or another plane is a different row.
- `store` is off and `preserve-thinking` is off.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b --vision --thinking on --preserve-thinking off --store off
```

The banner prints the loaded plane, MTP, thinking, and vision.

## Table

| Thinking | Vision | Result | Prefill | Decode |
|---|---|---|---|---|
| on | on | pass | 1149.66 tok/s (1713 tok in 1.49 s) | 42.73 tok/s (244 tok in 5.71 s) |

## Search

- 7 December 2026.
- Queries: "1149.66 OR 42.73 Qwen4-35B-A3B coding", "Qwen4-35B-A3B tok/s prefill decode coding agent M5", and "Qwen4-35B-A3B DeepSWE NL2Repo Terminal-Bench".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find 1149.66 and 42.73 in those sources.

## Corrections

Later finds are appended here. The sections above stay as committed.

### 7 December 2026 — instruct card

Same plane, MTP off, and vision on. The instruct card passed at 1360.00 tok/s prefill and 37.50 tok/s decode. A search on 7 December 2026 did not find 1360.00 and 37.50 in these sources.

- Queries: "1360.00 OR 37.50 Qwen4-35B-A3B coding vision instruct", and "Qwen4-35B-A3B vision coding agent tok/s M5 Pro half MTP off thinking off".
- Closest overlaps were [an RTX 4060 Ti coding-agent report](https://llamaperf.com/) at about 40 tok/s decode and 1397 tok/s prefill, and [an RX 9070 XT agent run](https://github.com/kr4ckhe4d/local-llm-benchmarks) at 105.8 tok/s with MTP and a 50/63 agent score. Those scores are not this harness rate.
- The thinking row above stays the earlier measurement.

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b --vision --thinking off --mtp off
```

| Thinking | Vision | MTP | Result | Prefill | Decode |
|---|---|---|---|---|---|
| off | on | off | pass | 1360.00 tok/s (2040 tok in 1.50 s) | 37.50 tok/s (192 tok in 5.12 s) |
