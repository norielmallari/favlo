# Synthetic prompt, half cache, MTP on

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one synthetic-prompt run on `half` with MTP on. It is a recorded run, not a format bound. The MTP-off table on this plane is [synthetic-prompt-half.md](synthetic-prompt-half.md).

## Remainder

On an M5 Pro with 48 GB, the fp8-e50 pack with `half` keys and values and MTP on at depth 3 passed a cold instruct prompt.

- A 512-token prompt prefilled at 1356.80 tok/s and decoded 128 tokens at 32.05 tok/s.
- A 1024-token prompt prefilled at 1564.20 tok/s and decoded 128 tokens at 31.27 tok/s.
- A 4096-token prompt prefilled at 1580.60 tok/s and decoded 128 tokens at 31.21 tok/s.
- A 10000-token prompt prefilled at 1417.26 tok/s and decoded 128 tokens at 30.70 tok/s.
- The end-to-end rates, prefill plus decode, were 146.45, 243.04, 631.39, and 901.87 tok/s.

A search on 10 December 2026 did not find that table.

## Predecessors

- Method. [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) defaults to a 512-token prompt and 128 generated tokens. [`mlx_lm.benchmark`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/benchmark.py) defaults to a 512-token prompt. [Artificial Analysis](https://artificialanalysis.ai/methodology/performance-benchmarking) times a prompt of about 10000 tokens and reports output speed and time to first token.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. The same harness on this pack with MTP off recorded 1362.93 tok/s prefill and 44.22 tok/s decode at 512 tokens, and 1390.91 tok/s prefill and 44.83 tok/s decode at 10000 tokens, on 10 December 2026. That table is [synthetic-prompt-half.md](synthetic-prompt-half.md).
- Rate. [An oMLX oQ4e row on an M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/qwxeiqlp) reports 1158 tok/s prefill and 75.0 tok/s generation at 1k, and 1965 tok/s prefill and 68.2 tok/s generation at 4k, with MTP on.
- Rate. [The qwen4.chat catalog](https://qwen4.chat/benchmark) lists an oQ4e Lightning MTP row on an M5 Pro with 64 GB at 1092 tok/s prefill and 94.2 tok/s generation at 1k, and 3203 tok/s prefill and 79.9 tok/s generation at 4k.
- Rate. [A Strix Halo row](https://llamaperf.com/) reports 1411 tok/s prefill and 81.7 tok/s decode at 100k with MTP-6. [A Strix Halo bench](https://github.com/gufo-org/gufo/blob/main/docs/internal/models/qwen4-35b-a3b/BENCHMARKS.md) reports about 32 tok/s autoregressive decode and about 70 tok/s with MTP on Flash-Next Q4.
- Rate. None of them is this `half` table with 128 decoded tokens and MTP on at depth 3.

## Rule

MTP is on at depth 3. Thinking is off, so the request uses the instruct card and `reasoning.effort` `none`. Temperature is 0. The banner prints the loaded plane.

- Each measured prompt is one user message and encodes to that length under the chat template, including the template tokens.
- A 64-token warmup runs first.
- The measured prompts start with different labels, so each prefill is a cache miss.
- Decode is filled to 128 tokens at every length.
- The end-to-end rate adds the prefill tokens to the decode tokens and adds those two clocks.
- A banner that prints `mtp off` or `thinking on` is a different row.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command synthetic -- uv run python -m harness.synthetic --model qwen4_35b_a3b --thinking off --mtp on
```

The banner prints the loaded plane, MTP, thinking, and the decode cap.

## Table

The packed folder is `<snapshot>-fp8-e50`. Language projections and MTP projections are fp8. Of the routed experts, 5248 are fp8 and 5248 are fp4. Keys and values are `half`. MTP depth is 3. Nonce `937f110e`.

| Prompt tokens | Prefill | Decode | End to end |
|---:|---|---|---|
| 512 | 1356.80 tok/s (512 tok in 0.38 s) | 32.05 tok/s (128 tok in 3.99 s) | 146.45 tok/s (640 tok in 4.37 s) |
| 1024 | 1564.20 tok/s (1024 tok in 0.65 s) | 31.27 tok/s (128 tok in 4.09 s) | 243.04 tok/s (1152 tok in 4.74 s) |
| 4096 | 1580.60 tok/s (4096 tok in 2.59 s) | 31.21 tok/s (128 tok in 4.10 s) | 631.39 tok/s (4224 tok in 6.69 s) |
| 10000 | 1417.26 tok/s (10000 tok in 7.06 s) | 30.70 tok/s (128 tok in 4.17 s) | 901.87 tok/s (10128 tok in 11.23 s) |

## Search

- 10 December 2026.
- Queries: "1356.80 OR 1564.20 OR 1580.60 OR 1417.26 Qwen4-35B-A3B prefill tok/s", and "32.05 OR 31.27 OR 31.21 OR 30.70 Qwen4-35B-A3B tok/s MTP".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find 1356.80, 1564.20, 1580.60, 1417.26, 32.05, 31.27, 31.21, or 30.70.

## Corrections

Later finds are appended here. The sections above stay as committed.
