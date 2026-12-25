# Coding agent, text, CUDA

Measurement note for the CUDA runtime of `qwen35_4b`. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records text coding-agent runs on mixed caption weights with int8 keys and values and MTP off. It is a recorded run, not a format bound.

## Remainder

On a GeForce RTX 3070 Laptop GPU with 8192 MiB, the mixed caption pack with int8 keys and values and MTP off passed the text coding agent. Thinking on recorded 540.44 tok/s prefill over 3194 tokens and 37.23 tok/s decode over 2006 tokens. Thinking off recorded 828.39 tok/s prefill over 2626 tokens and 38.07 tok/s decode over 375 tokens. A search on 25 December 2026 did not find that pair.

## Predecessors

- Method. The ledger writes `ledger.py` through the coding tools, restarts serve so a later turn loads the prefix from disk, then checks the chat contract. Exit 0 requires `collect` to return 6, 0, and -6. Which tools were called is not the result.
- Model. [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). The card publishes vision and agent scores and says throughput varies by framework. It does not publish this harness rate.
- Rate. [ModelFit](https://modelfit.io/bench/) records 96.8 tok/s decode and 2988.3 tok/s prefill for Qwen3.5 4B Instruct Q4_K_M on an RTX 3070 in Ollama. [Will It Run AI](https://willitrunai.com/can-run/qwen-3.5-4b-on-rtx-3070-8gb) estimates about 55.9 tok/s decode and 3863 tok/s prefill for Q4_K_M on an RTX 3070 8GB. [GPUfit](https://gpufit.tech/can-i-run/qwen3-5-4b/on/rtx-3070/) estimates 40–54 tok/s for UD-Q8_K_XL and labels that estimate as not a benchmark. The Metal text coding agent, in [coding-text.md](coding-text.md), recorded 738.46 / 28.26 tok/s on the thinking card with `fp8_e4m3`. None of those is this mixed-weight text table.

## Rule

MTP is off. Thinking on uses the thinking card. Thinking off uses the instruct card. The banner prints the loaded plane. This table is the pair whose banners printed `kv int8`, `mtp off`, `vision off`, `video off`, `store off`, and `preserve off`. A banner that prints `vision on`, `video on`, or `preserve on` is a different row. A later request loaded the prefix from disk.

## Command

```text
uv run python -m harness.coding --model qwen35_4b --thinking on --store off --preserve-thinking off
uv run python -m harness.coding --model qwen35_4b --thinking off --store off --preserve-thinking off
```

The banner prints the loaded plane, MTP, thinking, vision, video, store, and preserve.

## Table

| Thinking | Vision | Result | Prefill | Decode |
|---|---|---|---|---|
| on | off | pass | 540.44 tok/s (3194 tok in 5.91 s) | 37.23 tok/s (2006 tok in 53.88 s) |
| off | off | pass | 828.39 tok/s (2626 tok in 3.17 s) | 38.07 tok/s (375 tok in 9.85 s) |

## Search

25 December 2026.

- Queries: "Qwen3.5-4B RTX 3070 tokens per second int8 vision benchmark 2026", "Qwen3.5 4B Instruct Q4_K_M Ollama RTX 3070 measured prefill decode tok/s", and "Qwen3.5-4B GeForce RTX 3070 prefill decode tok/s coding agent".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find 540.44 and 37.23, or 828.39 and 38.07, as this text coding agent.

## Corrections

Later finds are appended here. The sections above stay as committed.
