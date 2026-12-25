# Coding agent, vision, CUDA mixed caption pack

Measurement note for the CUDA runtime of `qwen35_4b`. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records vision coding-agent runs on mixed caption weights with int8 keys and values and MTP off. It is a recorded run, not a format bound. The earlier int8-pack vision runs are in [coding-vision-cuda.md](coding-vision-cuda.md).

## Remainder

On a GeForce RTX 3070 Laptop GPU with 8192 MiB, the mixed caption pack with int8 keys and values and MTP off passed the vision coding agent. Thinking on recorded 829.50 tok/s prefill over 4977 tokens and 46.92 tok/s decode over 1644 tokens. Thinking off recorded 866.25 tok/s prefill over 4158 tokens and 39.59 tok/s decode over 578 tokens. A search on 25 December 2026 did not find that pair.

## Predecessors

- Method. The ledger writes `ledger.py` through the coding tools, restarts serve so a later turn loads the prefix from disk, then checks the chat contract. Exit 0 requires `collect` to return 6, 0, and -6. Which tools were called is not the result. The still is the seeded horse.
- Model. [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). The card publishes vision and agent scores and says throughput varies by framework. It does not publish this harness rate.
- Rate. [ModelFit](https://modelfit.io/bench/) records 96.8 tok/s decode and 2988.3 tok/s prefill for Qwen3.5 4B Instruct Q4_K_M on an RTX 3070 in Ollama. [Will It Run AI](https://willitrunai.com/can-run/qwen-3.5-4b-on-rtx-3070-8gb) estimates about 55.9 tok/s decode and 3863 tok/s prefill for Q4_K_M on an RTX 3070 8GB. [GPUfit](https://gpufit.tech/can-i-run/qwen3-5-4b/on/rtx-3070/) estimates 40–54 tok/s for UD-Q8_K_XL and labels that estimate as not a benchmark. The CUDA int8-pack vision coding agent, in [coding-vision-cuda.md](coding-vision-cuda.md), recorded 773.16 / 51.09 tok/s thinking and 709.64 / 42.35 tok/s instruct. None of those is this mixed-weight vision table.

## Rule

MTP is off. Thinking on uses the thinking card. Thinking off uses the instruct card. The banner prints the loaded plane. This table is the pair whose banners printed `kv int8`, `mtp off`, `vision on`, `video off`, `store off`, and `preserve off`. A banner that prints `vision off`, `video on`, or `preserve on` is a different row. A later request loaded the prefix from disk.

## Command

```text
uv run python -m harness.coding --model qwen35_4b --vision --thinking on --store off --preserve-thinking off
uv run python -m harness.coding --model qwen35_4b --vision --thinking off --store off --preserve-thinking off
```

The banner prints the loaded plane, MTP, thinking, vision, video, store, and preserve.

## Table

| Thinking | Vision | Result | Prefill | Decode |
|---|---|---|---|---|
| on | on | pass | 829.50 tok/s (4977 tok in 6.00 s) | 46.92 tok/s (1644 tok in 35.04 s) |
| off | on | pass | 866.25 tok/s (4158 tok in 4.80 s) | 39.59 tok/s (578 tok in 14.60 s) |

## Search

25 December 2026.

- Queries: "Qwen3.5-4B RTX 3070 tokens per second int8 vision benchmark 2026", "Qwen3.5 4B Instruct Q4_K_M Ollama RTX 3070 measured prefill decode tok/s", and "Qwen3.5-4B GeForce RTX 3070 prefill decode tok/s vision coding agent".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find 829.50 and 46.92, or 866.25 and 39.59, as this mixed-weight vision coding agent.

## Corrections

Later finds are appended here. The sections above stay as committed.
