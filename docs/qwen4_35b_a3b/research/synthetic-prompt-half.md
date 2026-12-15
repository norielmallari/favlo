# Synthetic prompt, half cache

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one synthetic-prompt run on `half`. It is a recorded run, not a format bound.

## Remainder

On an M5 Pro with 48 GB, the fp8-e20 pack with `half` keys and values and MTP off passed a cold instruct prompt.

- A 512-token prompt prefilled at 1414.54 tok/s and decoded 128 tokens at 42.13 tok/s.
- A 1024-token prompt prefilled at 1612.84 tok/s and decoded 128 tokens at 42.24 tok/s.
- A 4096-token prompt prefilled at 1602.93 tok/s and decoded 128 tokens at 41.51 tok/s.
- A 10000-token prompt prefilled at 1365.09 tok/s and decoded 128 tokens at 41.60 tok/s.
- The end-to-end rates, prefill plus decode, were 188.24, 314.75, 748.94, and 972.91 tok/s.

A search on 7 December 2026 did not find that table.

## Predecessors

- Method. [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) defaults to a 512-token prompt and 128 generated tokens. [`mlx_lm.benchmark`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/benchmark.py) defaults to a 512-token prompt. [Artificial Analysis](https://artificialanalysis.ai/methodology/performance-benchmarking) times a prompt of about 10000 tokens and reports output speed and time to first token.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. [An MLX 4-bit text run on an M5 Pro with 64 GB](https://github.com/pratikgx/local-ai-field-notes/blob/main/notes/2026-12-03-qwen4-35b-a3b.md) reports 1603 tok/s prefill and 69.8 tok/s decode at 512 tokens, and 2071 tok/s prefill and 63.7 tok/s decode at 4096, with 256 generated tokens and MTP unused. [A later run on the same machine](https://github.com/pratikgx/local-ai-field-notes/blob/main/notes/2026-12-04-qwen4-35b-a3b-round2.md) reports 1554 tok/s prefill and 64.2 tok/s decode at 512, and 1509 tok/s prefill and 53.4 tok/s decode at 128K.
- Rate. [An oMLX 4-bit row on an M5 Pro with 64 GB](https://omlx.ai/benchmarks/performance/ulsjggi4) reports 1152 tok/s prefill and 47.4 tok/s generation at 1k, and 1403 tok/s prefill and 51.3 tok/s generation at 4k.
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
| 512 | 1414.54 tok/s (512 tok in 0.36 s) | 42.13 tok/s (128 tok in 3.04 s) | 188.24 tok/s (640 tok in 3.40 s) |
| 1024 | 1612.84 tok/s (1024 tok in 0.63 s) | 42.24 tok/s (128 tok in 3.03 s) | 314.75 tok/s (1152 tok in 3.66 s) |
| 4096 | 1602.93 tok/s (4096 tok in 2.56 s) | 41.51 tok/s (128 tok in 3.08 s) | 748.94 tok/s (4224 tok in 5.64 s) |
| 10000 | 1365.09 tok/s (10000 tok in 7.33 s) | 41.60 tok/s (128 tok in 3.08 s) | 972.91 tok/s (10128 tok in 10.41 s) |

## Search

- 7 December 2026.
- Queries: "1414.54 OR 1612.84 OR 1602.93 OR 1365.09 Qwen4-35B-A3B prefill tok/s", "42.13 OR 42.24 OR 41.51 OR 41.60 Qwen4-35B-A3B tok/s", and "Qwen4-35B-A3B M5 Pro 1554 OR 64.2 OR 1152 OR 47.4 prefill decode".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find 1414.54, 1612.84, 1602.93, or 1365.09 in those sources.

## Corrections

Later finds are appended here. The sections above stay as committed.

An earlier run of the same command on 7 December 2026 recorded 1407.05 / 47.16, 1594.14 / 47.20, 1605.29 / 45.86, and 1455.45 / 45.54 tok/s. A later run the same day, before the 32-row activation stage, recorded 1423.52 / 41.99, 1579.63 / 38.44, 1613.87 / 42.46, and 1447.88 / 41.00 tok/s. The 1436.00 / 42.00, 1603.91 / 42.90, 1433.85 / 38.46, and 1479.11 / 39.25 table replaced both. The table above replaces that one.

The same command on the fp8-e50 pack, 5248 of 10496 routed experts in fp8, recorded 1289.76 / 39.62, 1509.92 / 40.03, 1534.83 / 39.27, and 1240.57 / 38.41 tok/s. The clocks were 512 tok in 0.40 s and 128 in 3.23 s, 1024 in 0.68 s and 128 in 3.20 s, 4096 in 2.67 s and 128 in 3.26 s, and 10000 in 8.06 s and 128 in 3.33 s. End to end was 176.31, 296.91, 712.31, and 889.20 tok/s. A search on 7 December 2026 for those four prefill rates and those four decode rates did not find this table. The overlaps were other machines and other quants, including about 40 tok/s decode on a 24 GB M5 with MTP on.

The same command after attention stages eight keys and the partial combine stays in that command recorded 1292.16 / 39.66, 1022.13 / 40.10, 1400.38 / 39.46, and 1311.63 / 35.54 tok/s. The clocks were 512 tok in 0.40 s and 128 in 3.23 s, 1024 in 1.00 s and 128 in 3.19 s, 4096 in 2.92 s and 128 in 3.24 s, and 10000 in 7.62 s and 128 in 3.60 s. End to end was 176.31, 274.94, 685.71, and 902.67 tok/s. A search on 7 December 2026 for 1292.16, 1022.13, 1400.38, 1311.63, 39.66, 40.10, 39.46, and 35.54 did not find this table. The overlaps were other machines and other quants, including about 40 tok/s decode on a 24 GB M5 with MTP on and about 35 tok/s without MTP at a 48k prompt.

The same command on the current fp8-e50 pack, still 5248 of 10496 routed experts in fp8, recorded 1424.10 / 47.80, 1614.50 / 47.58, 1617.25 / 47.44, and 1437.94 / 46.05 tok/s. The clocks were 512 tok in 0.36 s and 128 in 2.68 s, 1024 in 0.63 s and 128 in 2.69 s, 4096 in 2.53 s and 128 in 2.70 s, and 10000 in 6.95 s and 128 in 2.78 s. End to end was 210.53, 346.99, 807.65, and 1040.90 tok/s. Nonce `ad98a4ac`. A search on 8 December 2026 for 1424.10, 1614.50, 1617.25, 1437.94, 47.80, 47.58, 47.44, and 46.05 did not find this table. The overlaps were other machines and other quants, including about 47.4 tok/s generation on an M5 Pro, about 47.9 tok/s decode on an RTX 3050, and about 1447 tok/s prefill on an M4 Max.

The same command on the fp8-e50 pack after the checkpoint was replaced, still 5248 of 10496 routed experts in fp8, recorded 1384.24 / 44.95, 1596.23 / 46.27, 1606.25 / 41.83, and 1368.03 / 44.99 tok/s. The clocks were 512 tok in 0.37 s and 128 in 2.85 s, 1024 in 0.64 s and 128 in 2.77 s, 4096 in 2.55 s and 128 in 3.06 s, and 10000 in 7.31 s and 128 in 2.84 s. End to end was 198.76, 337.83, 752.94, and 997.83 tok/s. Nonce `87a1e8a7`. A search on 8 December 2026 for 1384.24, 1596.23, 1606.25, 1368.03, 44.95, 46.27, 41.83, and 44.99 did not find this table. The overlaps were other machines and other quants, including about 1595 tok/s prefill and 41.8 tok/s decode at 195k on an M5 Pro with MTP on, and about 44.99 GB of system memory on that same run.

The same command on the fp8-e50 pack recorded 1352.07 / 44.21, 1575.53 / 45.67, 1599.78 / 45.96, and 1475.02 / 44.08 tok/s. The clocks were 512 tok in 0.38 s and 128 in 2.90 s, 1024 in 0.65 s and 128 in 2.80 s, 4096 in 2.56 s and 128 in 2.78 s, and 10000 in 6.78 s and 128 in 2.90 s. End to end was 195.12, 333.91, 791.01, and 1046.28 tok/s. Nonce `c3014eda`. A search on 9 December 2026 for 1352.07, 1575.53, 1599.78, 1475.02, 44.21, 45.67, 45.96, and 44.08 did not find this table. The overlaps were other machines and other quants, including about 1476 tok/s prefill at 1k on an M5 Max with MTP on, about 1438 tok/s prefill and 82.2 tok/s generation at 1k on an M5 Pro with MTP on, 1554 tok/s prefill and 64.2 tok/s decode at 512 on 4-bit MLX, and 44.08 GB of system memory on a 16-core M5 Pro.

The same command on the fp8-e50 pack after the vocabulary projection was repacked, still 5248 of 10496 routed experts in fp8, recorded 1362.93 / 44.22, 1583.65 / 45.39, 1592.20 / 44.08, and 1390.91 / 44.83 tok/s. The clocks were 512 tok in 0.38 s and 128 in 2.89 s, 1024 in 0.65 s and 128 in 2.82 s, 4096 in 2.57 s and 128 in 2.90 s, and 10000 in 7.19 s and 128 in 2.86 s. End to end was 195.72, 331.99, 772.21, and 1007.76 tok/s. Nonce `34db525d`. A search on 10 December 2026 for 1362.93, 1583.65, 1592.20, 1390.91, 44.22, 45.39, 44.08, and 44.83 did not find this table. The overlaps were other machines and other quants, including about 16023 tok/s prefill and 206 tok/s decode on an RTX 5090, 1554 tok/s prefill and 64.2 tok/s decode at 512 on 4-bit MLX on an M5 Pro, about 1158 tok/s prefill and 75 tok/s decode at 1k on an M5 Pro with MTP on, and 44.08 GB of system memory on that same class of run.
