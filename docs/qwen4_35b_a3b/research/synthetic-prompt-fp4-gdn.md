# Synthetic prompt, fp4 experts and Gated DeltaNet projections

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one synthetic-prompt run on the all-fp4 expert pack after `linear_attn.in_proj_z` and `linear_attn.out_proj` moved to fp4. It is a recorded run, not a format bound. The earlier pack, with those projections in fp16, is [synthetic-prompt-fp4.md](synthetic-prompt-fp4.md).

## Remainder

On an M5 Pro with 48 GB, the GPTQ-FOEM fp4 expert pack with fp4 Gated DeltaNet `in_proj_z` and `out_proj`, `half` keys and values, and MTP off passed a cold instruct prompt.

- A 512-token prompt prefilled at 1415.57 tok/s and decoded 128 tokens at 52.70 tok/s.
- A 1024-token prompt prefilled at 1619.75 tok/s and decoded 128 tokens at 55.21 tok/s.
- A 4096-token prompt prefilled at 1592.39 tok/s and decoded 128 tokens at 56.52 tok/s.
- A 10000-token prompt prefilled at 1451.64 tok/s and decoded 128 tokens at 50.59 tok/s.
- The end-to-end rates, prefill plus decode, were 229.39, 390.51, 874.53, and 1075.16 tok/s.

A search on 17 December 2026 did not find that table.

## Predecessors

- Method. [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) defaults to a 512-token prompt and 128 generated tokens. [`mlx_lm.benchmark`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/benchmark.py) defaults to a 512-token prompt. [Artificial Analysis](https://artificialanalysis.ai/methodology/performance-benchmarking) times a prompt of about 10000 tokens and reports output speed and time to first token.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. [A plain MLX 4-bit run on a 64 GB M5 Pro](https://huggingface.co/datasets/pratikgx/qwen4-35b-a3b-m5-pro-mac-mini-bench) reports 1603 tok/s prefill and 69.8 tok/s decode at 512 tokens, and 2071 tok/s prefill and 63.7 tok/s decode at 4096, with 256 generated tokens.
- Rate. [An oMLX 4-bit row on a 20-core M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/2rw1vjxn) reports 2697 tok/s prefill and 58.1 tok/s generation at 32k.
- Rate. [Splash 1.8.2 on a 16-core M5 Pro with 48 GB](https://github.com/Anionex/qwen4-mac-recipes) reports about 2320 tok/s prefill and 102.3 tok/s decode at 4096, with a draft and 256 generated tokens.
- Rate. [Splash 1.8.0 on a 16-core M5 Pro with 48 GB](https://github.com/incoai/splash/issues/1142) reports about 2540 tok/s prefill at 2K for UD-Q4_K_M with a draft model. That decode ceiling is a counting prompt, not this 128-token fill.
- Rate. None of them is this GPTQ-FOEM table with fp4 Gated DeltaNet `in_proj_z` and `out_proj`, 128 decoded tokens, `half` keys and values, and MTP off.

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
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b_fp4 --command synthetic -- uv run python -m harness.synthetic --model qwen4_35b_a3b_fp4 --thinking off --mtp off
```

The banner prints the loaded plane, MTP, thinking, and the decode cap.

## Table

The packed folder is the all-fp4 expert pack. Language projections are fp8, except `self_attn.o_proj`, which is fp16. `linear_attn.in_proj_qkv` stays fp8. `linear_attn.in_proj_z` and `linear_attn.out_proj` are fp4. Of the routed experts, including the MTP block, 0 are fp8 and 10496 are fp4. The fp4 expert images and those two Gated DeltaNet projections were rewritten with GPTQ and FOEM. Keys and values are `half`. Nonce `cf23c92f`.

| Prompt tokens | Prefill | Decode | End to end |
|---:|---|---|---|
| 512 | 1415.57 tok/s (512 tok in 0.36 s) | 52.70 tok/s (128 tok in 2.43 s) | 229.39 tok/s (640 tok in 2.79 s) |
| 1024 | 1619.75 tok/s (1024 tok in 0.63 s) | 55.21 tok/s (128 tok in 2.32 s) | 390.51 tok/s (1152 tok in 2.95 s) |
| 4096 | 1592.39 tok/s (4096 tok in 2.57 s) | 56.52 tok/s (128 tok in 2.26 s) | 874.53 tok/s (4224 tok in 4.83 s) |
| 10000 | 1451.64 tok/s (10000 tok in 6.89 s) | 50.59 tok/s (128 tok in 2.53 s) | 1075.16 tok/s (10128 tok in 9.42 s) |

## Search

- 17 December 2026.
- Queries: "Qwen4-35B-A3B M5 Pro 48GB prefill decode tok/s 512 4096", and "Qwen4-35B-A3B M5 Pro 1600 tok/s prefill 55 tok/s decode half KV".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find this four-length table. The overlaps were other quants and other decode lengths, including 1603 tok/s prefill and 69.8 tok/s decode at 512 on a 64 GB M5 Pro with 256 generated tokens, about 2320 tok/s prefill and 102.3 tok/s decode at 4096 on Splash 1.8.2 with a draft, and 2697 tok/s prefill and 58.1 tok/s generation at 32k on a 20-core oMLX row.

## Corrections

Later finds are appended here. The sections above stay as committed.
