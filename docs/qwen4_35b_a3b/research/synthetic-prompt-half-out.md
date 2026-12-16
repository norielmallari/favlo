# Synthetic prompt, half cache, half output projections

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one synthetic-prompt run on `half` with MTP off. It is a recorded run, not a format bound. The earlier fp8-e20 and fp8-e50 tables are [synthetic-prompt-half.md](synthetic-prompt-half.md).

## Remainder

On an M5 Pro with 48 GB, the fp8-e50 pack with `self_attn.o_proj` and `linear_attn.out_proj` in fp16, `half` keys and values, and MTP off passed a cold instruct prompt.

- A 512-token prompt prefilled at 1313.64 tok/s and decoded 128 tokens at 39.35 tok/s. End to end was 175.82 tok/s.
- A 1024-token prompt prefilled at 1558.27 tok/s and decoded 128 tokens at 41.74 tok/s. End to end was 308.85 tok/s.
- A 4096-token prompt prefilled at 1361.31 tok/s and decoded 128 tokens at 41.14 tok/s. End to end was 690.20 tok/s.
- A 10000-token prompt prefilled at 1265.48 tok/s and decoded 128 tokens at 31.18 tok/s. End to end was 843.30 tok/s.
- A search on 15 December 2026 did not find this four-length table with 128 decoded tokens and MTP off.

## Predecessors

- Method. The synthetic prompt sends one user message of an exact length and stops. Temperature is 0. Decode is filled to 128. Each prefill is a cache miss. The end-to-end rate adds the prefill tokens to the decode tokens and adds those two clocks.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this rate table.
- Rate. [An MLX 4-bit text run on an M5 Pro with 64 GB](https://github.com/pratikgx/local-ai-field-notes/blob/main/notes/2026-12-04-qwen4-35b-a3b-round2.md) reports 1554 tok/s prefill and 64.2 tok/s decode at 512 tokens. [An oMLX oQ4e row on an M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/qwxeiqlp) reports 1158 tok/s prefill and 75.0 tok/s generation at 1k, and 1965 tok/s prefill and 68.2 tok/s generation at 4k, with MTP on. [A llama.cpp Metal row on an M5 with 24 GB](https://github.com/ggml-org/llama.cpp/discussions/33832) reports about 39–41 tok/s decode at 2K for UD-IQ2_M with MTP depth 1.
- Rate. None of them is this `half` table with 128 decoded tokens, MTP off, and the two output projections in fp16.

## Rule

MTP is off. The banner also prints depth 3; that depth is unused while MTP is off. Thinking is off, so the request uses the instruct card and `reasoning.effort` `none`. Temperature is 0. Decode is filled to 128. The banner prints the loaded plane.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command synthetic -- uv run python -m harness.synthetic --model qwen4_35b_a3b --thinking off --mtp off
```

The banner prints the loaded plane, MTP, thinking, and the decode cap.

## Table

The packed folder is `<snapshot>-fp8-e50-2`. Language projections are fp8, except `self_attn.o_proj` and `linear_attn.out_proj`, which are fp16. Of the routed experts, 5248 are fp8 and 5248 are fp4. Keys and values are `half`. Nonce `be073651`.

| Length | Prefill | Decode | End to end |
|---|---|---|---|
| 512 | 1313.64 tok/s (512 tok in 0.39 s) | 39.35 tok/s (128 tok in 3.25 s) | 175.82 tok/s (640 tok in 3.64 s) |
| 1024 | 1558.27 tok/s (1024 tok in 0.66 s) | 41.74 tok/s (128 tok in 3.07 s) | 308.85 tok/s (1152 tok in 3.73 s) |
| 4096 | 1361.31 tok/s (4096 tok in 3.01 s) | 41.14 tok/s (128 tok in 3.11 s) | 690.20 tok/s (4224 tok in 6.12 s) |
| 10000 | 1265.48 tok/s (10000 tok in 7.90 s) | 31.18 tok/s (128 tok in 4.11 s) | 843.30 tok/s (10128 tok in 12.01 s) |

## Search

- 15 December 2026.
- Queries: "1313.64 OR 1558.27 OR 1361.31 OR 1265.48 Qwen4-35B-A3B prefill tok/s", and "39.35 OR 41.74 OR 41.14 OR 31.18 Qwen4-35B-A3B decode tok/s".
- The hits were other machines and other quants, including about 39–41 tok/s decode on a 24 GB M5 with MTP on, about 1554 tok/s prefill and 64.2 tok/s decode at 512 on 4-bit MLX, and about 1158 tok/s prefill and 75 tok/s decode at 1k on an M5 Pro with MTP on.

## Corrections

The Gated DeltaNet state is float. The same pack, `half` keys and values, and MTP off were measured again on 15 December 2026. Nonce `71a0053d`.

| Length | Prefill | Decode | End to end |
|---|---|---|---|
| 512 | 1363.84 tok/s (512 tok in 0.38 s) | 42.24 tok/s (128 tok in 3.03 s) | 187.68 tok/s (640 tok in 3.41 s) |
| 1024 | 1582.98 tok/s (1024 tok in 0.65 s) | 41.77 tok/s (128 tok in 3.06 s) | 310.51 tok/s (1152 tok in 3.71 s) |
| 4096 | 1435.20 tok/s (4096 tok in 2.85 s) | 38.83 tok/s (128 tok in 3.30 s) | 686.83 tok/s (4224 tok in 6.15 s) |
| 10000 | 1430.02 tok/s (10000 tok in 6.99 s) | 42.84 tok/s (128 tok in 2.99 s) | 1014.83 tok/s (10128 tok in 9.98 s) |

A search the same day for 1363.84, 1582.98, 1435.20, and 1430.02, and for 42.24, 41.77, 38.83, and 42.84, did not find this four-length table. The overlaps were other machines and other quants, including about 39–44 tok/s decode on a 24 GB M5 with MTP on.

Decode commits every layer, and that layer stays on one encoder. The same pack, `half` keys and values, and MTP off were measured again on 15 December 2026. Nonce `970efb88`.

| Length | Prefill | Decode | End to end |
|---|---|---|---|
| 512 | 1367.49 tok/s (512 tok in 0.37 s) | 45.35 tok/s (128 tok in 2.82 s) | 200.63 tok/s (640 tok in 3.19 s) |
| 1024 | 1590.05 tok/s (1024 tok in 0.64 s) | 45.89 tok/s (128 tok in 2.79 s) | 335.86 tok/s (1152 tok in 3.43 s) |
| 4096 | 1616.67 tok/s (4096 tok in 2.53 s) | 45.99 tok/s (128 tok in 2.78 s) | 795.48 tok/s (4224 tok in 5.31 s) |
| 10000 | 1357.39 tok/s (10000 tok in 7.37 s) | 44.47 tok/s (128 tok in 2.88 s) | 988.10 tok/s (10128 tok in 10.25 s) |

A search the same day for 1367.49, 1590.05, 1616.67, and 1357.39, and for 45.35, 45.89, 45.99, and 44.47, did not find this four-length table. The overlaps were other machines and other quants, including about 44–45 tok/s decode on a 24 GB M5 with MTP on.

The next token's first layer is encoded from the device id while the draw is still running, and the host commits that layer before detokenizing when the turn will apply the token. The same pack, `half` keys and values, and MTP off were measured again on 16 December 2026. Nonce `061df14a`.

| Length | Prefill | Decode | End to end |
|---|---|---|---|
| 512 | 1366.49 tok/s (512 tok in 0.37 s) | 45.88 tok/s (128 tok in 2.79 s) | 202.53 tok/s (640 tok in 3.16 s) |
| 1024 | 1597.20 tok/s (1024 tok in 0.64 s) | 46.42 tok/s (128 tok in 2.76 s) | 338.82 tok/s (1152 tok in 3.40 s) |
| 4096 | 1541.38 tok/s (4096 tok in 2.66 s) | 41.24 tok/s (128 tok in 3.10 s) | 733.33 tok/s (4224 tok in 5.76 s) |
| 10000 | 1299.91 tok/s (10000 tok in 7.69 s) | 44.62 tok/s (128 tok in 2.87 s) | 959.09 tok/s (10128 tok in 10.56 s) |

A search the same day for Qwen4-35B-A3B prefill and decode on an M5 Pro with 48 GB, in the band of about 40–50 tok/s decode and about 1300–1600 tok/s prefill, did not find this four-length table. Queries: "Qwen4-35B-A3B M5 Pro 48GB tok/s decode prefill", and "Qwen4-35B-A3B M5 Pro 48 GB 40 to 50 tok/s decode". The same-hardware hits were 4-bit runs, including about 1490 tok/s prefill and 96.5 tok/s decode at 1k and about 2482 tok/s prefill and 77.1 tok/s decode at 4k on oMLX, and about 1313 tok/s prefill and 65.8 tok/s decode at 4k on another oMLX row.

The one-token fp8 expert product reads four codes through the lookup. The same pack, `half` keys and values, and MTP off were measured again on 17 December 2026. Nonce `ec6da2bf`.

| Length | Prefill | Decode | End to end |
|---|---|---|---|
| 512 | 1317.73 tok/s (512 tok in 0.39 s) | 44.81 tok/s (128 tok in 2.86 s) | 196.92 tok/s (640 tok in 3.25 s) |
| 1024 | 1584.01 tok/s (1024 tok in 0.65 s) | 47.40 tok/s (128 tok in 2.70 s) | 343.88 tok/s (1152 tok in 3.35 s) |
| 4096 | 1611.18 tok/s (4096 tok in 2.54 s) | 46.72 tok/s (128 tok in 2.74 s) | 800.00 tok/s (4224 tok in 5.28 s) |
| 10000 | 1355.44 tok/s (10000 tok in 7.38 s) | 46.88 tok/s (128 tok in 2.73 s) | 1001.78 tok/s (10128 tok in 10.11 s) |

A search the same day for Qwen4-35B-A3B on an M5 Pro with 48 GB, prefill around 1300–1600 tok/s and decode around 45–48 tok/s, did not find this four-length table. Queries: "Qwen4-35B-A3B M5 Pro 48GB tok/s prefill decode", and "Qwen4-35B-A3B M5 Pro 48 GB 40 to 50 tok/s decode". The overlaps were other quants, including about 1643 tok/s prefill and 80.8 tok/s decode at 1k on oMLX oQ4e with MTP, about 1794 tok/s prefill and 98.5 tok/s decode at 1k and about 2698 tok/s prefill and 95.7 tok/s decode at 4k on 4-bit oMLX, about 1554 tok/s prefill and 64.2 tok/s decode at 512 on 4-bit MLX with 64 GB, and about 2540 tok/s prefill at 2k and about 150 tok/s coding decode on Splash UD-Q4_K_M.
