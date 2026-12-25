# Synthetic prompt, CUDA mixed caption pack

Measurement note for the CUDA runtime of `qwen35_4b`. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one synthetic-prompt run on mixed caption weights with int8 keys and values. It is a recorded run, not a format bound.

## Remainder

On a GeForce RTX 3070 Laptop GPU with 8192 MiB, the mixed caption pack with int8 keys and values and MTP off passed a cold instruct prompt.

- A 512-token prompt prefilled at 1183.10 tok/s and decoded 128 tokens at 49.07 tok/s.
- A 1024-token prompt prefilled at 1106.17 tok/s and decoded 128 tokens at 49.59 tok/s.
- A 4096-token prompt prefilled at 1126.12 tok/s and decoded 128 tokens at 41.84 tok/s.
- A 10000-token prompt prefilled at 924.44 tok/s and decoded 128 tokens at 31.89 tok/s.
- The end-to-end rates, prefill plus decode, were 210.53, 328.21, 630.45, and 682.94 tok/s.

A search on 25 December 2026 did not find that table.

## Predecessors

- Method. [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) defaults to a 512-token prompt and 128 generated tokens. [Artificial Analysis](https://artificialanalysis.ai/methodology/performance-benchmarking) times a prompt of about 10000 tokens and reports output speed and time to first token.
- Model. [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). The card publishes vision and agent scores and says throughput varies by framework. It does not publish this harness rate.
- Rate. [ModelFit](https://modelfit.io/bench/) records 96.8 tok/s decode and 2988.3 tok/s prefill for Qwen3.5 4B Instruct Q4_K_M on an RTX 3070 in Ollama. [Will It Run AI](https://willitrunai.com/can-run/qwen-3.5-4b-on-rtx-3070-8gb) estimates about 55.9 tok/s decode and 3863 tok/s prefill for Q4_K_M on an RTX 3070 8GB. [GPUfit](https://gpufit.tech/can-i-run/qwen3-5-4b/on/rtx-3070/) estimates 40–54 tok/s for UD-Q8_K_XL and labels that estimate as not a benchmark. [An Unsloth Studio run on an RTX 3070 Ti](https://llm-bench.io/benchmarks/cmv9nxuea000801obvw74la4z) records 958.2 tok/s prefill and 15.9 tok/s decode for Qwen3.5-4B-MTP Q8_0. The Metal synthetic table, in [synthetic-prompt.md](synthetic-prompt.md), recorded 1322.13 / 40.37 at 512 and 874.93 / 13.61 at 10000 on an M5 Pro with `fp8_e4m3`. None of those is this mixed-weight CUDA table.

## Rule

MTP is off. The banner also prints depth 3; that depth is unused while MTP is off. Thinking is off, so the request uses the instruct card and `reasoning.effort` `none`. Temperature is 0. The banner prints the loaded plane.

- Each measured prompt is one user message and encodes to that length under the chat template, including the template tokens.
- A 64-token warmup runs first.
- The measured prompts start with different labels, so each prefill is a cache miss.
- Decode is filled to 128 tokens at every length.
- The end-to-end rate adds the prefill tokens to the decode tokens and adds those two clocks.
- A banner that prints `half` or `thinking on` is a different row.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen35_4b --command synthetic -- uv run python -m harness.synthetic --model qwen35_4b --thinking off
```

The banner prints the loaded plane, MTP, thinking, and the decode cap.

## Table

The packed folder is the mixed caption pack. Vision matrices, full-attention projections, and the tied embedding are half. Gated DeltaNet, FFN, and the key/value cache stay int8. Nonce `24192cdb`.

| Prompt tokens | Prefill | Decode | End to end |
|---:|---|---|---|
| 512 | 1183.10 tok/s (512 tok in 0.43 s) | 49.07 tok/s (128 tok in 2.61 s) | 210.53 tok/s (640 tok in 3.04 s) |
| 1024 | 1106.17 tok/s (1024 tok in 0.93 s) | 49.59 tok/s (128 tok in 2.58 s) | 328.21 tok/s (1152 tok in 3.51 s) |
| 4096 | 1126.12 tok/s (4096 tok in 3.64 s) | 41.84 tok/s (128 tok in 3.06 s) | 630.45 tok/s (4224 tok in 6.70 s) |
| 10000 | 924.44 tok/s (10000 tok in 10.82 s) | 31.89 tok/s (128 tok in 4.01 s) | 682.94 tok/s (10128 tok in 14.83 s) |

## Search

25 December 2026.

- Queries: "Qwen3.5-4B RTX 3070 llama.cpp prefill tok/s decode 2026", "Qwen3.5 4B Instruct RTX 3070 tokens per second pp512 tg128", "Qwen3.5-4B GeForce RTX 3070 Laptop prefill decode tok/s 4096 10000", "Qwen3.5 4B Instruct Q4_K_M Ollama RTX 3070 measured prefill decode tok/s ModelFit", "llm-bench.io qwen3.5-4b RTX 3070 prefill tok/s", and "Ollama Qwen3.5 4B Q4_K_M RTX 3070 prefill decode tok/s 4k context".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find this four-length table. The overlaps were other quants, other decode lengths, and estimates, including 2988.3 tok/s prefill and 96.8 tok/s decode for Q4_K_M on an RTX 3070 in Ollama, 958.2 tok/s prefill and 15.9 tok/s decode for Q8_0 on an RTX 3070 Ti, and 55.9 tok/s decode with 3863 tok/s prefill as an RTX 3070 8GB estimate.

## Corrections

Later finds are appended here. The sections above stay as committed.
