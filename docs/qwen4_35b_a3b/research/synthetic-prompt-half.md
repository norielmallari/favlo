# Synthetic prompt, half cache

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one synthetic-prompt run on `half`. It is a recorded run, not a format bound.

## Remainder

On an M5 Pro with 48 GB, the fp8-e20 pack with `half` keys and values and MTP off passed a cold instruct prompt.

- A 512-token prompt prefilled at 1423.52 tok/s and decoded 128 tokens at 41.99 tok/s.
- A 1024-token prompt prefilled at 1579.63 tok/s and decoded 128 tokens at 38.44 tok/s.
- A 4096-token prompt prefilled at 1613.87 tok/s and decoded 128 tokens at 42.46 tok/s.
- A 10000-token prompt prefilled at 1447.88 tok/s and decoded 128 tokens at 41.00 tok/s.
- The end-to-end rates, prefill plus decode, were 187.68, 289.45, 761.08, and 1009.77 tok/s.

A search on 7 December 2026 did not find that table.

## Predecessors

- Method. [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) defaults to a 512-token prompt and 128 generated tokens. [`mlx_lm.benchmark`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/benchmark.py) defaults to a 512-token prompt. [Artificial Analysis](https://artificialanalysis.ai/methodology/performance-benchmarking) times a prompt of about 10000 tokens and reports output speed and time to first token.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. [An MLX 4-bit text run on an M5 Pro with 64 GB](https://github.com/pratikgx/local-ai-field-notes/blob/main/notes/2026-12-03-qwen4-35b-a3b.md) reports 1603 tok/s prefill and 69.8 tok/s decode at 512 tokens, and 2071 tok/s prefill and 63.7 tok/s decode at 4096, with 256 generated tokens and MTP unused.
- Rate. [An oMLX oQ4e row on an M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/qwxeiqlp) reports 1158 tok/s prefill and 75.0 tok/s generation at 1k, and 1965 tok/s prefill and 68.2 tok/s generation at 4k, with MTP on.
- Rate. [An oMLX FP8 row on an M5 Pro with 64 GB](https://omlx.ai/benchmarks/performance/3oknwiro) reports 281.6 tok/s prefill and 29.6 tok/s generation at 1k, and 532.9 tok/s prefill and 28.1 tok/s generation at 4k.
- Rate. [A llama.cpp Metal row on an M5 with 32 GB](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/44) reports about 293 tok/s prefill at 10.2K tokens and about 31 tok/s settled decode for UD-IQ4_XS with q8_0 keys and values.
- Rate. None of them is this `half` table with 128 decoded tokens and MTP off.

## Rule

MTP is off. The banner also prints depth 3; that depth is unused while MTP is off. Thinking is off, so the request uses the instruct card and `reasoning.effort` `none`. Temperature is 0. The banner prints the loaded plane.

- Each measured prompt is one user message and encodes to that length under the chat template, including the template tokens.
- A 64-token warmup runs first.
- The measured prompts start with different labels, so each prefill is a cache miss.
- Decode is filled to 128 tokens at every length.
- The end-to-end rate adds the prefill tokens to the decode tokens and adds those two clocks.
- A banner that prints `fp8_e4m3` or `thinking on` is a different row.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command synthetic -- uv run python -m harness.synthetic --model qwen4_35b_a3b --thinking off --mtp off
```

The banner prints the loaded plane, MTP, thinking, and the decode cap.

## Table

The packed folder is `<snapshot>-fp8-e20`. Language projections are fp8. Of the routed experts, including the MTP block, 2099 are fp8 and 8397 are fp4. Keys and values are `half`.

| Prompt tokens | Prefill | Decode | End to end |
|---:|---|---|---|
| 512 | 1423.52 tok/s (512 tok in 0.36 s) | 41.99 tok/s (128 tok in 3.05 s) | 187.68 tok/s (640 tok in 3.41 s) |
| 1024 | 1579.63 tok/s (1024 tok in 0.65 s) | 38.44 tok/s (128 tok in 3.33 s) | 289.45 tok/s (1152 tok in 3.98 s) |
| 4096 | 1613.87 tok/s (4096 tok in 2.54 s) | 42.46 tok/s (128 tok in 3.01 s) | 761.08 tok/s (4224 tok in 5.55 s) |
| 10000 | 1447.88 tok/s (10000 tok in 6.91 s) | 41.00 tok/s (128 tok in 3.12 s) | 1009.77 tok/s (10128 tok in 10.03 s) |

## Search

- 7 December 2026.
- Queries: "1423.52 OR 1579.63 OR 1613.87 OR 1447.88 Qwen4-35B-A3B prefill tok/s", "Qwen4-35B-A3B M5 Pro pp512 OR pp1024 OR pp4096 tg128 prefill tok/s", and "1423.52 OR 1579.63 OR 1447.88 OR 41.99 Qwen4-35B-A3B tok/s".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find 1423.52, 1579.63, 1613.87, or 1447.88 in those sources.

## Corrections

Later finds are appended here. The sections above stay as committed.

An earlier run of the same command on 7 December 2026 recorded 1407.05 / 47.16, 1594.14 / 47.20, 1605.29 / 45.86, and 1455.45 / 45.54 tok/s. The table above replaces that run.
