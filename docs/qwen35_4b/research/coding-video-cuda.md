# Coding agent, video, CUDA

Measurement note for the CUDA runtime of `qwen35_4b`. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records the video coding-agent run on mixed caption weights and int8 keys and values with MTP off. It is a recorded run, not a format bound.

## Remainder

On a GeForce RTX 3070 Laptop GPU with 8192 MiB, the mixed caption pack with int8 keys and values, MTP off, thinking off, and video on passed the coding agent at 288.44 tok/s prefill over 5512 tokens and 36.03 tok/s decode over 632 tokens. A search on 25 December 2026 did not find that pair.

## Predecessors

- Method. The ledger writes `ledger.py` through the coding tools, restarts serve so a later turn loads the prefix from disk, then checks the chat contract. Exit 0 requires `collect` to return 6, 0, and -6. Which tools were called is not the result. The clip is the seeded horse.
- Model. [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). The card publishes vision and agent scores and says throughput varies by framework. It does not publish this harness rate.
- Rate. [ModelFit](https://modelfit.io/bench/) records 96.8 tok/s decode and 2988.3 tok/s prefill for Qwen3.5 4B Instruct Q4_K_M on an RTX 3070 in Ollama. [Will It Run AI](https://willitrunai.com/can-run/qwen-3.5-4b-on-rtx-3070-8gb) estimates about 55.9 tok/s decode and 3863 tok/s prefill for Q4_K_M on an RTX 3070 8GB. [GPUfit](https://gpufit.tech/can-i-run/qwen3-5-4b/on/rtx-3070/) estimates 40–54 tok/s for UD-Q8_K_XL and labels that estimate as not a benchmark. The CUDA vision coding agent, in [coding-vision-cuda.md](coding-vision-cuda.md), recorded 709.64 / 42.35 tok/s on the instruct card with a still. None of those is this mixed-weight video table.

## Rule

MTP is off. Thinking off uses the instruct card. The banner prints the loaded plane. This table is the row whose banner printed `kv int8`, `mtp off`, `thinking off`, `vision off`, and `video on`. A banner that prints `video off` or a still is a different row. A later request loaded the prefix from disk.

## Command

```text
uv run python -m harness.coding --model qwen35_4b --video --thinking off --store off --preserve-thinking off
```

The banner prints the loaded plane, MTP, thinking, vision, and video.

## Table

| Thinking | Video | Result | Prefill | Decode |
|---|---|---|---|---|
| off | on | pass | 288.44 tok/s (5512 tok in 19.11 s) | 36.03 tok/s (632 tok in 17.54 s) |

## Search

25 December 2026.

- Queries: "Qwen3.5-4B RTX 3070 tokens per second video coding agent 2026", "Qwen3.5-4B GeForce RTX 3070 prefill decode tok/s int8", and "Qwen3.5 4B Instruct Q4_K_M Ollama RTX 3070 measured prefill decode tok/s".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find 288.44 and 36.03 as this video coding agent.

## Corrections

Later finds are appended here. The sections above stay as committed.

- 25 December 2026. A later run on the same pack, after CUDA half prefill moved to the 64×64 `gemm_f16` tile, passed at 599.24 tok/s prefill over 5495 tokens and 29.30 tok/s decode over 647 tokens. A search on 25 December 2026 still finds 2988.3 tok/s prefill and 96.8 tok/s decode for Qwen3.5 4B Instruct Q4_K_M on an RTX 3070 in Ollama, and 55.9 tok/s decode with 3863 tok/s prefill as an RTX 3070 8GB estimate. Neither is this video coding agent.

```text
uv run python -m harness.coding --model qwen35_4b --video --thinking off --store off --preserve-thinking off
```

| Thinking | Video | Result | Prefill | Decode |
|---|---|---|---|---|
| off | on | pass | 599.24 tok/s (5495 tok in 9.17 s) | 29.30 tok/s (647 tok in 22.08 s) |
