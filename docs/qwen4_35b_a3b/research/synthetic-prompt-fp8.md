# Synthetic prompt, fp8 key cache

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one synthetic-prompt run on `fp8_e4m3` with MTP off. It is a recorded run, not a format bound.

## Remainder

On an M5 Pro with 48 GB, the fp8-e50 pack with `self_attn.o_proj` and `linear_attn.out_proj` in fp16, `fp8_e4m3` keys and values, and MTP off passed a cold instruct prompt. Prefill was 1353.48, 1576.45, 1604.68, and 1463.64 tok/s. Decode was 41.47, 45.37, 44.57, and 43.82 tok/s. A search on 17 December 2026 did not find this four-length table.

## Predecessors

- Method. The synthetic prompt sends one user message of an exact length and stops. Temperature is 0. Decode is filled to 128. Each prefill is a cache miss. The end-to-end rate adds the prefill tokens to the decode tokens and adds those two clocks.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this rate table.
- Rate. The same harness on this pack with `half` keys and values recorded 1366.49 tok/s prefill and 45.88 tok/s decode at 512 tokens. That table is [synthetic-prompt-half-out.md](synthetic-prompt-half-out.md).
- Rate. [Splash 1.8.0 on a 16-core M5 Pro with 48 GB](https://github.com/incoai/splash/issues/1142) reports about 2540 tok/s prefill at 2K and about 150 tok/s single-lane coding decode for UD-Q4_K_M. [An oMLX 4-bit row on an M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance?cursor=WyJwZXJmb3JtYW5jZTpoaWRlX3NwZWNwcmVmaWxsPTEiLCIyMDI2LTEyLTA2IDA5OjExOjQzIiw2OTg4MjQsMiwyLDEwXQ%3D%3D&hide_specprefill=1) reports 1418 tok/s prefill and 90.3 tok/s generation at 1k, and 2115 tok/s prefill and 86.1 tok/s generation at 4k. [An oMLX 4-bit row on a 20-core M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/t7zn6vuw) reports 1313 tok/s prefill and 65.8 tok/s generation at 4k.

## Rule

MTP is off. The banner also prints depth 3; that depth is unused while MTP is off. Thinking is off, so the request uses the instruct card and `reasoning.effort` `none`. Temperature is 0. Decode is filled to 128. The loaded plane is `fp8_e4m3`.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command synthetic -- uv run python -m harness.synthetic --model qwen4_35b_a3b --thinking off --mtp off
```

The banner prints the loaded plane, MTP, thinking, and the decode cap.

## Table

The packed folder is `<snapshot>-fp8-e50-2`. Language projections are fp8, except `self_attn.o_proj` and `linear_attn.out_proj`, which are fp16. Of the routed experts, 5248 are fp8 and 5248 are fp4. Keys and values are `fp8_e4m3`. Nonce `5815baa3`.

| Length | Prefill | Decode | End to end |
|---|---|---|---|
| 512 | 1353.48 tok/s (512 tok in 0.38 s) | 41.47 tok/s (128 tok in 3.09 s) | 184.44 tok/s (640 tok in 3.47 s) |
| 1024 | 1576.45 tok/s (1024 tok in 0.65 s) | 45.37 tok/s (128 tok in 2.82 s) | 331.99 tok/s (1152 tok in 3.47 s) |
| 4096 | 1604.68 tok/s (4096 tok in 2.55 s) | 44.57 tok/s (128 tok in 2.87 s) | 779.34 tok/s (4224 tok in 5.42 s) |
| 10000 | 1463.64 tok/s (10000 tok in 6.83 s) | 43.82 tok/s (128 tok in 2.92 s) | 1038.77 tok/s (10128 tok in 9.75 s) |

## Search

- 17 December 2026.
- Queries: "Qwen4-35B-A3B M5 Pro 48GB tok/s prefill decode", and "Qwen4-35B-A3B M5 Pro 48 GB 1400 to 1600 tok/s prefill 40 to 45 tok/s decode".
- The hits were other quants on that machine, including about 1418–2115 tok/s prefill and 86–90 tok/s decode at 1k and 4k on 4-bit oMLX, about 2540 tok/s prefill and 150 tok/s coding decode on Splash UD-Q4_K_M, and this pack's own `half` table at 45.88 tok/s decode at 512. None of those is this `fp8_e4m3` four-length table.

## Corrections

Later finds are appended here. The sections above stay as committed.

The same protocol passed again on 17 December 2026 after the fp8 value mix used the 128-wide probability tile. Nonce `cb188188`. Prefill was 1275.39, 1513.73, 1308.43, and 1452.16 tok/s. Decode was 41.52, 44.11, 44.55, and 44.82 tok/s. The command is the one above with `--decode 128` and lengths 512, 1024, 4096, and 10000.

| Length | Prefill | Decode | End to end |
|---|---|---|---|
| 512 | 1275.39 tok/s (512 tok in 0.40 s) | 41.52 tok/s (128 tok in 3.08 s) | 183.91 tok/s (640 tok in 3.48 s) |
| 1024 | 1513.73 tok/s (1024 tok in 0.68 s) | 44.11 tok/s (128 tok in 2.90 s) | 321.79 tok/s (1152 tok in 3.58 s) |
| 4096 | 1308.43 tok/s (4096 tok in 3.13 s) | 44.55 tok/s (128 tok in 2.87 s) | 704.00 tok/s (4224 tok in 6.00 s) |
| 10000 | 1452.16 tok/s (10000 tok in 6.89 s) | 44.82 tok/s (128 tok in 2.86 s) | 1038.77 tok/s (10128 tok in 9.75 s) |

A search the same day for Qwen4-35B-A3B on an M5 Pro with 48 GB, prefill around 1300–1500 tok/s and decode around 40–45 tok/s, did not find this table. The overlaps were other quants, including about 1285 tok/s prefill and 90.4 tok/s decode at 1k on 4-bit oMLX, about 2540 tok/s prefill at 2k and about 150 tok/s coding decode on Splash UD-Q4_K_M, and the table in the section above.
