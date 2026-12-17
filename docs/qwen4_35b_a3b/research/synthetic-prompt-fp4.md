# Synthetic prompt, fp4 experts

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one synthetic-prompt run on the all-fp4 expert pack with `half` keys and values. It is a recorded run, not a format bound.

## Remainder

On an M5 Pro with 48 GB, the GPTQ-FOEM fp4 expert pack with `half` keys and values and MTP off passed a cold instruct prompt.

- A 512-token prompt prefilled at 1438.43 tok/s and decoded 128 tokens at 48.59 tok/s.
- A 1024-token prompt prefilled at 1646.31 tok/s and decoded 128 tokens at 49.94 tok/s.
- A 4096-token prompt prefilled at 1642.92 tok/s and decoded 128 tokens at 49.24 tok/s.
- A 10000-token prompt prefilled at 1454.54 tok/s and decoded 128 tokens at 48.88 tok/s.
- The end-to-end rates, prefill plus decode, were 214.05, 362.26, 829.86, and 1066.11 tok/s.

A search on 17 December 2026 did not find that table.

## Predecessors

- Method. [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) defaults to a 512-token prompt and 128 generated tokens. [`mlx_lm.benchmark`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/benchmark.py) defaults to a 512-token prompt. [Artificial Analysis](https://artificialanalysis.ai/methodology/performance-benchmarking) times a prompt of about 10000 tokens and reports output speed and time to first token.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. [An MLX hybrid run on a 16-core M5 Pro with 48 GB](https://github.com/Anionex/qwen4-hybrid-mlx) reports about 2217 tok/s prefill and 92.6 tok/s decode at 512 tokens, and about 2558 tok/s prefill and 85.2 tok/s decode at 4096, with 256 generated tokens and a draft model.
- Rate. [An oMLX oQ4e row on a 20-core M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/v2pynrzz) reports 1828 tok/s prefill and 79.8 tok/s generation at 4k with MTP on.
- Rate. [Splash 1.8.0 on a 16-core M5 Pro with 48 GB](https://github.com/incoai/splash/issues/1142) reports about 2540 tok/s prefill at 2K for UD-Q4_K_M with a draft model. That decode ceiling is a counting prompt, not this 128-token fill.
- Rate. [An oMLX 4-bit row on a 20-core M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/2rw1vjxn) reports 2697 tok/s prefill and 58.1 tok/s generation at 32k.
- Rate. [Splash 1.8.2 on a 16-core M5 Pro with 48 GB](https://github.com/Anionex/qwen4-mac-recipes) reports about 2320 tok/s prefill and 102.3 tok/s decode at 4096, with a draft and 256 generated tokens.
- Rate. None of them is this GPTQ-FOEM fp4 table with 128 decoded tokens, `half` keys and values, and MTP off.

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

The packed folder is the all-fp4 expert pack. Language projections are fp8, except `self_attn.o_proj` and `linear_attn.out_proj`, which are fp16. Of the routed experts, including the MTP block, 0 are fp8 and 10496 are fp4. The fp4 expert images were rewritten with GPTQ and FOEM. Keys and values are `half`. Decode reads the fp4 E8M0 scale from the lookup. Nonce `b89c9ce4`.

| Prompt tokens | Prefill | Decode | End to end |
|---:|---|---|---|
| 512 | 1438.43 tok/s (512 tok in 0.36 s) | 48.59 tok/s (128 tok in 2.63 s) | 214.05 tok/s (640 tok in 2.99 s) |
| 1024 | 1646.31 tok/s (1024 tok in 0.62 s) | 49.94 tok/s (128 tok in 2.56 s) | 362.26 tok/s (1152 tok in 3.18 s) |
| 4096 | 1642.92 tok/s (4096 tok in 2.49 s) | 49.24 tok/s (128 tok in 2.60 s) | 829.86 tok/s (4224 tok in 5.09 s) |
| 10000 | 1454.54 tok/s (10000 tok in 6.88 s) | 48.88 tok/s (128 tok in 2.62 s) | 1066.11 tok/s (10128 tok in 9.50 s) |

## Search

- 17 December 2026.
- Queries: "Qwen4-35B-A3B M5 Pro 48GB fp4 prefill decode tok/s 512 4096", and "Qwen4-35B-A3B M5 Pro 48 GB 1500 tok/s prefill 49 tok/s decode".
- The predecessors in this note are the overlaps those queries returned.
- Queries the same day, after the E8M0 lookup: "Qwen4-35B-A3B M5 Pro 48GB prefill decode tok/s 512 4096".
- The search did not find this four-length table. The overlaps were other quants and other decode lengths, including about 2217 tok/s prefill and 92.6 tok/s decode at 512 with a draft model, about 2320 tok/s prefill and 102.3 tok/s decode at 4096 on Splash 1.8.2 with a draft, about 2697 tok/s prefill and 58.1 tok/s generation at 32k on a 20-core oMLX row, and about 2540 tok/s prefill at 2K on Splash.

## Corrections

Later finds are appended here. The sections above stay as committed.
