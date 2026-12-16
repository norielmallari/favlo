# Page needle, fp8 key cache

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one page-mode needle run on `fp8_e4m3`. It is a recorded run, not a format bound. Page mode is a long-transcript rate. It is not a retrieval claim.

## Remainder

On an M5 Pro with 48 GB, the fp8-e50 pack with `fp8_e4m3` keys and values and MTP off passed a 65536-token page needle at depth 0.5 with thinking off. Prefill summed to 927.84 tok/s and decode summed to 36.77 tok/s. A search on 17 December 2026 did not find that pair.

## Predecessors

- Method. [Hsieh et al., RULER](https://arxiv.org/abs/2404.06654) and [Kamradt's needle](https://github.com/gkamradt/LLMTest_NeedleInAHaystack) plant a fact in one prompt. This harness pages `haystack.txt` with `read_file` until a window shows the magic-number line, then replies. A pass needs the number and a read of that line. The number may sit in the newest window.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this page-needle rate.
- Rate. The same page needle on this pack with `half` keys and values recorded 933.90 tok/s prefill and 32.44 tok/s decode. That row is [needle-page-half.md](needle-page-half.md).
- Rate. [Splash 1.8.0 on a 16-core M5 Pro with 48 GB](https://github.com/incoai/splash/issues/1142) reports about 2300 tok/s prefill at 32K and about 295 tok/s decode at 32K for UD-Q4_K_M. [An oMLX oQ6e row on an M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance?cursor=WyJwZXJmb3JtYW5jZTpoaWRlX3NwZWNwcmVmaWxsPTEiLCIyMDI2LTEyLTA4IDE1OjAyOjAyIiw3MTc5MTMsMiwyLDEwXQ%3D%3D&hide_specprefill=1) reports 1652 tok/s prefill and 62.1 tok/s generation at 64K with MTP on.

## Rule

`--mode page` is the default. Thinking is off. MTP is off. The banner also prints depth 3; that depth is unused while MTP is off. Seed is 0. Depth is 0.5. The loaded plane is `fp8_e4m3`.

The file is replayed inside tool results, so the finished transcript has to fit the 131072-token served window. This run closed at 45911 prompt tokens over five requests.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command needle -- uv run python -m harness.needle --model qwen4_35b_a3b --tokens 65536 --depth 0.5 --mtp off --thinking off --mode page
```

The banner prints the loaded plane, MTP, thinking, and the mode.

## Table

The packed folder is the fp8-e50 pack. Language projections are fp8, except `self_attn.o_proj` and `linear_attn.out_proj`, which are fp16. Of the routed experts, 5248 are fp8 and 5248 are fp4. Keys and values are `fp8_e4m3`.

| Plane | Tokens | Depth | MTP | Thinking | Result | Prefill | Decode |
|---|---:|---:|---|---|---|---|---|
| fp8_e4m3 | 65536 | 0.5 | off | off | pass | 927.84 tok/s (45761 tok in 49.32 s) | 36.77 tok/s (157 tok in 4.27 s) |

## Search

- 17 December 2026.
- Queries: "Qwen4-35B-A3B M5 Pro 48GB 64K tok/s prefill decode", and "Qwen4-35B-A3B page needle M5 Pro 48 GB".
- The hits were other quants and other protocols, including about 2300 tok/s prefill and 295 tok/s decode at 32K on Splash UD-Q4_K_M, about 1652 tok/s prefill and 62.1 tok/s generation at 64K on oMLX with MTP on, and this pack's own `half` page needle at 933.90 / 32.44 tok/s. None of those is this `fp8_e4m3` page-needle sum.
