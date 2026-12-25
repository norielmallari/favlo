# Synthetic prompt, CUDA int4 pack

Measurement note for the CUDA runtime of `qwen4_35b_a3b`. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one synthetic-prompt run on the nearest int4 expert pack with int8 keys and values. It is a recorded run, not a format bound.

## Remainder

On a GeForce RTX 3070 Laptop GPU with 8192 MiB, the nearest int4 pack with int8 keys and values and MTP off passed a cold instruct prompt.

- A 512-token prompt prefilled at 230.85 tok/s and decoded 128 tokens at 21.47 tok/s.
- A 1024-token prompt prefilled at 344.64 tok/s and decoded 128 tokens at 20.22 tok/s.
- A 4096-token prompt prefilled at 295.44 tok/s and decoded 128 tokens at 16.79 tok/s.
- A 10000-token prompt prefilled at 257.63 tok/s and decoded 128 tokens at 16.39 tok/s.
- The end-to-end rates, prefill plus decode, were 78.24, 123.87, 196.56, and 217.20 tok/s.

A search on 24 December 2026 did not find that table.

## Predecessors

- Method. [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) defaults to a 512-token prompt and 128 generated tokens. [Artificial Analysis](https://artificialanalysis.ai/methodology/performance-benchmarking) times a prompt of about 10000 tokens and reports output speed and time to first token.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. [A llama.cpp UD-Q4_K_XL run on an 8 GB RTX 3070 laptop](https://www.digitalpeakai.com/blog/qwen4-35b-a3b-prefill-tuning-on-8gb-rtx-3070.html) reports 512 to 627 tok/s prefill on a 4096-token prompt, 1050 tok/s prefill on a 58080-token prompt, and 22.43 tok/s decode after that long prompt, with MTP on.
- Rate. [A llama.cpp UD-IQ3_XXS row on a GeForce RTX 3070](https://llm-bench.io/benchmarks/cmxb2b48s071601lmv1z89lzi) reports 158.5 tok/s prefill and 34.0 tok/s decode.
- Rate. [A llama.cpp Q4_K_M run on a desktop RTX 3070](https://colemaxwell.dev/posts/qwen4-35b-a3b-q4-km-on-an-8gb-rtx-3070/) reports 372.6 tok/s prefill on a 4209-token prompt and 54 to 56 tok/s decode.
- Rate. None of them is this nearest-int4 table with int8 keys and values, 128 decoded tokens, and MTP off.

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
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command synthetic -- uv run python -m harness.synthetic --model qwen4_35b_a3b --thinking off
```

The banner prints the loaded plane, MTP, thinking, and the decode cap.

## Table

The packed folder is the nearest int4 expert pack. Language and vision matrices are nearest int8. Routed experts stay int4 in host memory. Keys and values are int8. Nonce `afc02929`.

| Prompt tokens | Prefill | Decode | End to end |
|---:|---|---|---|
| 512 | 230.85 tok/s (512 tok in 2.22 s) | 21.47 tok/s (128 tok in 5.96 s) | 78.24 tok/s (640 tok in 8.18 s) |
| 1024 | 344.64 tok/s (1024 tok in 2.97 s) | 20.22 tok/s (128 tok in 6.33 s) | 123.87 tok/s (1152 tok in 9.30 s) |
| 4096 | 295.44 tok/s (4096 tok in 13.86 s) | 16.79 tok/s (128 tok in 7.63 s) | 196.56 tok/s (4224 tok in 21.49 s) |
| 10000 | 257.63 tok/s (10000 tok in 38.82 s) | 16.39 tok/s (128 tok in 7.81 s) | 217.20 tok/s (10128 tok in 46.63 s) |

## Search

- 24 December 2026.
- Queries: "Qwen4-35B-A3B RTX 3070 llama.cpp tok/s decode prefill 2026", "Qwen4-35B-A3B RTX 3070 laptop 512 token prefill decode tok/s", and "Qwen4-35B-A3B RTX 3070 8GB 300 tok/s prefill 21 tok/s decode llama.cpp".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find this four-length table. The overlaps were other quants and other decode lengths, including 512 to 627 tok/s prefill at 4096 and 22.43 tok/s decode after 58080 tokens on an 8 GB RTX 3070 laptop, 158.5 tok/s prefill and 34.0 tok/s decode on llm-bench, and 372.6 tok/s prefill at 4209 tokens with 54 to 56 tok/s decode on a desktop RTX 3070.

## Corrections

Later finds are appended here. The sections above stay as committed.

- 24 December 2026. A later protocol run on the same pack, after the expert-mid quant, the one-pass expert pack, the later-prompt cache trim, the incremental indexer pool, the parallel router, the shared indexer pool, and the shared Gated DeltaNet and QSA activation quant, printed nonce `e64210cd`. A 512-token prompt prefilled at 253.21 tok/s and decoded 128 tokens at 21.31 tok/s. A 1024-token prompt prefilled at 383.52 tok/s and decoded at 20.79 tok/s. A 4096-token prompt prefilled at 311.99 tok/s and decoded at 18.27 tok/s. A 10000-token prompt prefilled at 280.66 tok/s and decoded at 17.58 tok/s. The end-to-end rates were 79.70, 130.46, 209.73, and 236.03 tok/s. The same search date still finds the laptop 4096-token prefill band at 512 to 627 tok/s and 22.43 tok/s decode after 58080 tokens.
- 25 December 2026. A later protocol run on the Q4_K expert pack with Q8_0 language linears and int8 keys and values printed nonce `765f844d`. A 512-token prompt prefilled at 227.13 tok/s and decoded 128 tokens at 19.35 tok/s. A 1024-token prompt prefilled at 326.37 tok/s and decoded at 17.44 tok/s. A 4096-token prompt prefilled at 281.26 tok/s and decoded at 15.76 tok/s. A 10000-token prompt prefilled at 255.83 tok/s and decoded at 15.84 tok/s. The end-to-end rates were 72.23, 109.92, 186.24, and 214.71 tok/s. A search on 25 December 2026 still finds the laptop 4096-token prefill band at 512 to 627 tok/s and 22.43 tok/s decode after 58080 tokens, and a no-drafter laptop decode near 14.8 tok/s at 131072 context.
- 24 December 2026. A later protocol run on that same Q4_K pack, after a prompt longer than one 1024-token chunk finished every chunk of one layer before the next layer and a fresh prompt returned the key window to the step that prompt needs, printed nonce `4fb445ab`. A 512-token prompt prefilled at 215.52 tok/s and decoded 128 tokens at 18.00 tok/s. A 1024-token prompt prefilled at 315.16 tok/s and decoded at 16.80 tok/s. A 4096-token prompt prefilled at 261.93 tok/s and decoded at 14.62 tok/s. A 10000-token prompt prefilled at 231.22 tok/s and decoded at 14.42 tok/s. The end-to-end rates were 67.44, 105.98, 173.11, and 194.32 tok/s. A search on 24 December 2026 still finds the laptop 4096-token prefill band at 512 to 627 tok/s and 22.43 tok/s decode after 58080 tokens, a no-drafter laptop decode near 14.8 tok/s at 131072 context, and a no-drafter 8 GB decode near 25.7 tok/s.
- 25 December 2026. A later protocol run on that same Q4_K pack, after the Q4_K decode and unpack loads moved to 32-bit words, printed nonce `4f9d881b`. A 512-token prompt prefilled at 208.76 tok/s and decoded 128 tokens at 19.36 tok/s. A 1024-token prompt prefilled at 308.10 tok/s and decoded at 18.36 tok/s. A 4096-token prompt prefilled at 258.95 tok/s and decoded at 16.45 tok/s. A 10000-token prompt prefilled at 234.91 tok/s and decoded at 16.90 tok/s. The end-to-end rates were 70.64, 111.95, 178.98, and 201.99 tok/s. A search on 25 December 2026 still finds the laptop 4096-token prefill band at 512 to 627 tok/s and 22.43 tok/s decode after 58080 tokens, a no-drafter laptop decode near 14.8 tok/s at 131072 context, a no-drafter 8 GB decode near 25.7 tok/s, and a desktop RTX 3070 pp512 of 402 tok/s with tg128 of 52 tok/s.
