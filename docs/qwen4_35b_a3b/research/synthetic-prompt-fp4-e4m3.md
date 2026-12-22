# Synthetic prompt, fp4 experts and fp8 keys and values

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one synthetic-prompt run on the all-fp4 expert pack with `self_attn.o_proj` in fp8 and `fp8_e4m3` keys and values. It is a recorded run, not a format bound. The earlier pack, with `half` keys and values, is [synthetic-prompt-fp4-fp8.md](synthetic-prompt-fp4-fp8.md).

## Remainder

On an M5 Pro with 48 GB, the GPTQ-FOEM fp4 expert pack with fp8 `self_attn.o_proj`, `fp8_e4m3` keys and values, and MTP off passed a cold instruct prompt.

- A 512-token prompt prefilled at 1271.73 tok/s and decoded 128 tokens at 57.07 tok/s.
- A 1024-token prompt prefilled at 1460.59 tok/s and decoded 128 tokens at 57.43 tok/s.
- A 4096-token prompt prefilled at 1505.26 tok/s and decoded 128 tokens at 56.38 tok/s.
- A 10000-token prompt prefilled at 1343.57 tok/s and decoded 128 tokens at 53.96 tok/s.
- The end-to-end rates, prefill plus decode, were 242.42, 393.17, 846.49, and 1032.42 tok/s.

A search on 22 December 2026 did not find that table.

## Predecessors

- Method. [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) defaults to a 512-token prompt and 128 generated tokens. [`mlx_lm.benchmark`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/benchmark.py) defaults to a 512-token prompt. [Artificial Analysis](https://artificialanalysis.ai/methodology/performance-benchmarking) times a prompt of about 10000 tokens and reports output speed and time to first token.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. [An oMLX 4-bit row on a 20-core M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/2rw1vjxn) reports 2697 tok/s prefill and 58.1 tok/s generation at 32k, and 2331 tok/s prefill and 52.1 tok/s generation at 4k.
- Rate. [An oMLX 4-bit row on a 20-core M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/2tonqkm0) reports 2585 tok/s prefill and 55.0 tok/s generation at 64k.
- Rate. [Splash 1.8.2 on a 16-core M5 Pro with 48 GB](https://github.com/Anionex/qwen4-mac-recipes) reports about 2320 tok/s prefill and 102.3 tok/s decode at 4096, with a draft and 256 generated tokens.
- Rate. [Splash 1.8.0 on a 16-core M5 Pro with 48 GB](https://github.com/incoai/splash/issues/1142) reports about 2540 tok/s prefill at 2K for UD-Q4_K_M with a draft model. That decode ceiling is a counting prompt, not this 128-token fill.
- Rate. None of them is this GPTQ-FOEM fp4 table with fp8 `self_attn.o_proj`, 128 decoded tokens, `fp8_e4m3` keys and values, and MTP off.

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
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b_fp4 --command synthetic -- uv run python -m harness.synthetic --model qwen4_35b_a3b_fp4 --thinking off --mtp off
```

The banner prints the loaded plane, MTP, thinking, and the decode cap.

## Table

The packed folder is the all-fp4 expert pack. Language projections are fp8, including `self_attn.o_proj`, `linear_attn.in_proj_z`, and `linear_attn.out_proj`. Of the routed experts, including the MTP block, 0 are fp8 and 10496 are fp4. The fp4 expert images were rewritten with GPTQ and FOEM. Keys and values are `fp8_e4m3`. Nonce `e43ded0b`.

| Prompt tokens | Prefill | Decode | End to end |
|---:|---|---|---|
| 512 | 1271.73 tok/s (512 tok in 0.40 s) | 57.07 tok/s (128 tok in 2.24 s) | 242.42 tok/s (640 tok in 2.64 s) |
| 1024 | 1460.59 tok/s (1024 tok in 0.70 s) | 57.43 tok/s (128 tok in 2.23 s) | 393.17 tok/s (1152 tok in 2.93 s) |
| 4096 | 1505.26 tok/s (4096 tok in 2.72 s) | 56.38 tok/s (128 tok in 2.27 s) | 846.49 tok/s (4224 tok in 4.99 s) |
| 10000 | 1343.57 tok/s (10000 tok in 7.44 s) | 53.96 tok/s (128 tok in 2.37 s) | 1032.42 tok/s (10128 tok in 9.81 s) |

## Search

- 22 December 2026.
- Queries: "Qwen4-35B-A3B M5 Pro 48GB prefill decode tok/s 512 4096", and "Qwen4-35B-A3B M5 Pro 48 GB 1200 tok/s prefill 57 tok/s decode".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find this four-length table. The overlaps were other quants and other decode lengths, including 2331 tok/s prefill and 52.1 tok/s generation at 4k on a 20-core oMLX row, 2585 tok/s prefill and 55.0 tok/s generation at 64k on another 20-core oMLX row, about 2320 tok/s prefill and 102.3 tok/s decode at 4096 on Splash 1.8.2 with a draft, and about 2540 tok/s prefill at 2K on Splash 1.8.0.

## Corrections

Later finds are appended here. The sections above stay as committed.

- 22 December 2026. After `attend_split_fp8` staged float tiles, a protocol-complete instruct run printed nonce `b8c6ea84`. Prefill and decode were 1254.76 / 56.97 at 512, 1460.16 / 58.89 at 1024, 1490.79 / 57.91 at 4096, and 1388.51 / 54.10 at 10000. End-to-end rates were 240.60, 401.39, 851.61, and 1058.31 tok/s. A search the same day still did not find that table.
- 22 December 2026. After the mixed-pack kernels took the same staged decode and 64-row prefill tiles, a protocol-complete instruct run on this pack printed nonce `dada60da`. Prefill and decode were 1271.47 / 56.60 at 512, 1453.29 / 55.22 at 1024, 1485.46 / 56.02 at 4096, and 1359.22 / 50.62 at 10000. End-to-end rates were 240.60, 381.46, 836.44, and 1024.06 tok/s. Queries that day were "Qwen4-35B-A3B M5 Pro 48GB prefill decode tok/s 512 4096", "Qwen4-35B-A3B M5 Pro 48 GB 1500 tok/s prefill 52 tok/s decode", "Qwen4-35B-A3B MLX 4-bit M5 Pro 512 tokens prefill decode 128", "Qwen4-35B-A3B oMLX M5 Pro tok/s decode 4k", and "Qwen4-35B-A3B M5 Pro 48 GB fp4 decode tok/s 10000". The search still did not find that table. The overlaps were other quants and other decode lengths, including 1472 tok/s prefill and 55.9 tok/s decode at 512 on an M5 Pro with 48 GB and 128 generated tokens, 1026.84 tok/s prefill and 44.83 tok/s decode at 512 on a 16-core MLX 4-bit row, 1603 tok/s prefill and 69.8 tok/s decode at 512 on a 64 GB M5 Pro with 256 generated tokens, 1382 tok/s prefill and 48.6 tok/s generation at 4k on a 20-core oMLX MTP row, 2585 tok/s prefill and 55.0 tok/s generation at 64k on another 20-core oMLX row, about 2320 tok/s prefill and 102.3 tok/s decode at 4096 on Splash 1.8.2 with a draft, and about 2540 tok/s prefill at 2K on Splash 1.8.0.
