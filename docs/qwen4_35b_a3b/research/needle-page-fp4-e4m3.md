# Page needle, fp4 experts and fp8 keys and values

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one page-mode needle run on the all-fp4 expert pack with `self_attn.o_proj` in fp8 and `fp8_e4m3` keys and values. It is a recorded run, not a format bound. Page mode is a long-transcript rate. It is not a retrieval claim. The earlier pack, with `half` keys and values, is [needle-page-fp4.md](needle-page-fp4.md).

## Remainder

On an M5 Pro with 48 GB, the GPTQ-FOEM fp4 expert pack with fp8 `self_attn.o_proj`, `fp8_e4m3` keys and values, and MTP off passed a 65536-token page needle at depth 0.5 with thinking off. Prefill summed to 923.35 tok/s and decode summed to 46.73 tok/s. A search on 22 December 2026 did not find that pair.

## Predecessors

- Method. [Hsieh et al., RULER](https://arxiv.org/abs/2404.06654) and [Kamradt's needle](https://github.com/gkamradt/LLMTest_NeedleInAHaystack) plant a fact in one prompt. This harness pages `haystack.txt` with `read_file` until a window shows the magic-number line, then replies. A pass needs the number and a read of that line. The number may sit in the newest window.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this page-needle rate.
- Task score. [An RTX 5060 Ti llama-server note](https://njannasch.dev/snippets/qwen-4-35b-a3b-mtp-5060ti/) reports 3/3 needle recall at a 60K context with 1733 tok/s prefill and 81.7 tok/s decode. [A DGX Spark recipe](https://github.com/sxuff/qwen4-35b-a3b-single-spark) reports 3/3 needle retrieval past 275K tokens. Those scores are not this paging protocol and not this plane.
- Rate. [An oMLX oQ4e row on a 16-core M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/xu9fve7w) reports 2780 tok/s prefill and 84.6 tok/s generation at 64k with MTP on. None of those runs is this page-needle sum.

## Rule

`--mode page` is the default. Thinking is off. MTP is off. The banner also prints depth 3; that depth is unused while MTP is off. Seed is 0. Depth is 0.5. The loaded plane is `fp8_e4m3`.

The file is replayed inside tool results, so the finished transcript has to fit the 131072-token served window. This run closed at 45911 prompt tokens over five requests.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b_fp4 --command needle -- uv run python -m harness.needle --model qwen4_35b_a3b_fp4 --tokens 65536 --depth 0.5 --mtp off --thinking off --mode page
```

The banner prints the loaded plane, MTP, thinking, and the mode.

## Table

The packed folder is the all-fp4 expert pack. Language projections are fp8, including `self_attn.o_proj`. Of the routed experts, including the MTP block, 0 are fp8 and 10496 are fp4. The fp4 expert images were rewritten with GPTQ and FOEM. Keys and values are `fp8_e4m3`.

| Plane | Tokens | Depth | MTP | Thinking | Result | Prefill | Decode |
|---|---:|---:|---|---|---|---|---|
| fp8_e4m3 | 65536 | 0.5 | off | off | pass | 923.35 tok/s (45761 tok in 49.56 s) | 46.73 tok/s (157 tok in 3.36 s) |

## Search

- 22 December 2026.
- Queries: "Qwen4-35B-A3B M5 Pro 48GB needle 64k prefill tok/s", and "Qwen4-35B-A3B M5 Pro 48 GB 920 tok/s prefill 47 tok/s decode page needle".
- The hits were other protocols, including about 2780 tok/s prefill and 84.6 tok/s generation at 64k on oMLX with MTP on, and 3/3 needle recall on other machines. None of those is this page-needle sum.

## Corrections

Later finds are appended here. The sections above stay as committed.
