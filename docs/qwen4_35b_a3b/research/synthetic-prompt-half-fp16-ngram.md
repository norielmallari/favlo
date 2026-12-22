# Synthetic prompt, fp8-e50 and fp16 n-gram

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one synthetic-prompt run on the fp8-e50 pack after the n-gram table moved to fp16. It is a recorded run, not a format bound. The earlier pack, with the n-gram table in fp8, is [synthetic-prompt-half-fp8-out.md](synthetic-prompt-half-fp8-out.md).

## Remainder

On an M5 Pro with 48 GB, the fp8-e50 pack with an fp16 n-gram table, fp8 `linear_attn.in_proj_z` and `out_proj`, fp16 `self_attn.o_proj`, `half` keys and values, and MTP off passed a cold instruct prompt.

- A 512-token prompt prefilled at 1355.84 tok/s and decoded 128 tokens at 49.67 tok/s.
- A 1024-token prompt prefilled at 1582.08 tok/s and decoded 128 tokens at 51.49 tok/s.
- A 4096-token prompt prefilled at 1603.40 tok/s and decoded 128 tokens at 44.61 tok/s.
- A 10000-token prompt prefilled at 1355.20 tok/s and decoded 128 tokens at 43.84 tok/s.
- The end-to-end rates, prefill plus decode, were 216.22, 366.88, 779.34, and 983.30 tok/s.

A search on 22 December 2026 did not find that table.

## Predecessors

- Method. [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) defaults to a 512-token prompt and 128 generated tokens. [`mlx_lm.benchmark`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/benchmark.py) defaults to a 512-token prompt. [Artificial Analysis](https://artificialanalysis.ai/methodology/performance-benchmarking) times a prompt of about 10000 tokens and reports output speed and time to first token.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) publishes evaluation scores for this checkpoint. Those scores are not this harness rate.
- Rate. [A plain MLX 4-bit run on a 64 GB M5 Pro](https://huggingface.co/datasets/pratikgx/qwen4-35b-a3b-m5-pro-mac-mini-bench) reports 1603 tok/s prefill and 69.8 tok/s decode at 512 tokens, and 2071 tok/s prefill and 63.7 tok/s decode at 4096, with 256 generated tokens. A repeat of that pack reports 1554 tok/s prefill and 64.2 tok/s decode at 512.
- Rate. [A qwen4-mlx stock run on an M5 Pro with 48 GB](https://github.com/lawrencehui/qwen4-mlx) reports 1472 tok/s prefill and 55.9 tok/s decode at 512, and 1981 tok/s prefill and 51.6 tok/s decode at 4096, with 128 generated tokens.
- Rate. [An oMLX 4-bit row on a 20-core M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/2tonqkm0) reports 1341 tok/s prefill and 65.9 tok/s generation at 4k.
- Rate. [Splash 1.8.2 on a 16-core M5 Pro with 48 GB](https://github.com/Anionex/qwen4-mac-recipes) reports about 2320 tok/s prefill and 102.3 tok/s decode at 4096, with a draft and 256 generated tokens.
- Rate. [Splash 1.8.0 on a 16-core M5 Pro with 48 GB](https://github.com/incoai/splash/issues/1142) reports about 2540 tok/s prefill at 2K for UD-Q4_K_M with a draft model. That decode ceiling is a counting prompt, not this 128-token fill.
- Rate. None of them is this fp8-e50 table with an fp16 n-gram, 128 decoded tokens, `half` keys and values, and MTP off.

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

The packed folder is the fp8-e50 pack. The n-gram table is fp16. Language projections are fp8, including `linear_attn.in_proj_qkv`, `linear_attn.in_proj_z`, and `linear_attn.out_proj`. `self_attn.o_proj` is fp16. Of the routed experts, including the MTP block, 5248 are fp8 and 5248 are fp4. Keys and values are `half`. Nonce `1fe11d88`.

| Prompt tokens | Prefill | Decode | End to end |
|---:|---|---|---|
| 512 | 1355.84 tok/s (512 tok in 0.38 s) | 49.67 tok/s (128 tok in 2.58 s) | 216.22 tok/s (640 tok in 2.96 s) |
| 1024 | 1582.08 tok/s (1024 tok in 0.65 s) | 51.49 tok/s (128 tok in 2.49 s) | 366.88 tok/s (1152 tok in 3.14 s) |
| 4096 | 1603.40 tok/s (4096 tok in 2.55 s) | 44.61 tok/s (128 tok in 2.87 s) | 779.34 tok/s (4224 tok in 5.42 s) |
| 10000 | 1355.20 tok/s (10000 tok in 7.38 s) | 43.84 tok/s (128 tok in 2.92 s) | 983.30 tok/s (10128 tok in 10.30 s) |

## Search

- 22 December 2026.
- Queries: "Qwen4-35B-A3B M5 Pro 48GB prefill decode tok/s 512 4096", "Qwen4-35B-A3B MLX 4-bit M5 Pro 512 tokens prefill decode 128", and "Qwen4-35B-A3B oMLX M5 Pro tok/s decode 4k".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find this four-length table. The overlaps were other quants and other decode lengths, including 1603 tok/s prefill and 69.8 tok/s decode at 512 on a 64 GB M5 Pro with 256 generated tokens, 1472 tok/s prefill and 55.9 tok/s decode at 512 on an M5 Pro with 48 GB and 128 generated tokens, 1341 tok/s prefill and 65.9 tok/s generation at 4k on a 20-core oMLX row with 48 GB, and about 2320 tok/s prefill and 102.3 tok/s decode at 4096 on Splash 1.8.2 with a draft.

## Corrections

Later finds are appended here. The sections above stay as committed.

- 22 December 2026. After mixed-pack decode staged the activation in `gemv_mixed_x4`, fp4 prefill groups used 64-row tiles, and `attend_split` loaded keys and values on eight simdgroups, a protocol-complete instruct run printed nonce `5800ff00`. Prefill and decode were 1261.13 / 52.65 at 512, 1504.48 / 51.71 at 1024, 1556.54 / 51.03 at 4096, and 1435.62 / 48.18 at 10000. End-to-end rates were 225.35, 364.56, 821.79, and 1051.71 tok/s. Queries that day were "Qwen4-35B-A3B M5 Pro 48GB prefill decode tok/s 512 4096", "Qwen4-35B-A3B M5 Pro 48 GB 1500 tok/s prefill 52 tok/s decode", "Qwen4-35B-A3B MLX 4-bit M5 Pro 512 tokens prefill decode 128", "Qwen4-35B-A3B oMLX M5 Pro tok/s decode 4k", and "Qwen4-35B-A3B M5 Pro 48 GB fp4 decode tok/s 10000". The search still did not find that table. The overlaps were other quants and other decode lengths, including 1472 tok/s prefill and 55.9 tok/s decode at 512 on an M5 Pro with 48 GB and 128 generated tokens, 1026.84 tok/s prefill and 44.83 tok/s decode at 512 on a 16-core MLX 4-bit row, 1603 tok/s prefill and 69.8 tok/s decode at 512 on a 64 GB M5 Pro with 256 generated tokens, 1382 tok/s prefill and 48.6 tok/s generation at 4k on a 20-core oMLX MTP row, 2585 tok/s prefill and 55.0 tok/s generation at 64k on another 20-core oMLX row, about 2320 tok/s prefill and 102.3 tok/s decode at 4096 on Splash 1.8.2 with a draft, and about 2540 tok/s prefill at 2K on Splash 1.8.0.
