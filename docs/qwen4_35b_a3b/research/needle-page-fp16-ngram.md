# Page needle, fp16 n-gram

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one page-mode needle run on the fp8-e50 pack after the n-gram table moved to fp16, with `half` keys and values. It is a recorded run, not a format bound. Page mode is a long-transcript rate. It is not a retrieval claim.

## Remainder

On an M5 Pro with 48 GB, the fp8-e50 pack with an fp16 n-gram table, `half` keys and values, and MTP off passed a 65536-token page needle at depth 0.5 with thinking off. Prefill summed to 932.38 tok/s and decode summed to 35.84 tok/s. A search on 22 December 2026 did not find that pair.

## Predecessors

- Method. [Hsieh et al., RULER](https://arxiv.org/abs/2404.06654) and [Kamradt's needle](https://github.com/gkamradt/LLMTest_NeedleInAHaystack) plant a fact in one prompt. This harness pages `haystack.txt` with `read_file` until a window shows the magic-number line, then replies. A pass needs the number and a read of that line. The number may sit in the newest window.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this page-needle rate.
- Task score. [A 64 GB M5 Pro MLX 4-bit run](https://huggingface.co/datasets/pratikgx/qwen4-35b-a3b-m5-pro-mac-mini-bench) reports needle retrieval 8/8 at 32k and 64k. That score is not this paging protocol.
- Rate. The same page needle on this pack with an fp8 n-gram table recorded 933.90 tok/s prefill and 32.44 tok/s decode. That row is [needle-page-half.md](needle-page-half.md).
- Rate. [An oMLX oQ4e row on a 20-core M5 Pro with 64 GB](https://omlx.ai/benchmarks/performance/88cpkoch) reports 2642 tok/s prefill and 74.5 tok/s generation at 64k with MTP on. None of those runs is this page-needle sum.

## Rule

`--mode page` is the default. Thinking is off. MTP is off. The banner also prints depth 3; that depth is unused while MTP is off. Seed is 0. Depth is 0.5. The loaded plane is `half`.

The file is replayed inside tool results, so the finished transcript has to fit the 131072-token served window. This run closed at 45911 prompt tokens over five requests.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command needle -- uv run python -m harness.needle --model qwen4_35b_a3b --tokens 65536 --depth 0.5 --mtp off --thinking off --mode page
```

The banner prints the loaded plane, MTP, thinking, and the mode.

## Table

The packed folder is the fp8-e50 pack. The n-gram table is fp16. Language projections are fp8, including `linear_attn.in_proj_qkv`, `linear_attn.in_proj_z`, and `linear_attn.out_proj`. `self_attn.o_proj` is fp16. Of the routed experts, including the MTP block, 5248 are fp8 and 5248 are fp4. Keys and values are `half`.

| Plane | Tokens | Depth | MTP | Thinking | Result | Prefill | Decode |
|---|---:|---:|---|---|---|---|---|
| half | 65536 | 0.5 | off | off | pass | 932.38 tok/s (45761 tok in 49.08 s) | 35.84 tok/s (157 tok in 4.38 s) |

## Search

- 22 December 2026.
- Queries: "Qwen4-35B-A3B needle 65536 M5 Pro tok/s", and "Qwen4-35B-A3B M5 Pro 48GB 64K tok/s prefill decode".
- The hits were other protocols, including 8/8 needle retrieval on a 64 GB M5 Pro MLX 4-bit run, about 2642 tok/s prefill and 74.5 tok/s generation at 64k on oMLX with MTP on, and this pack's earlier `half` page needle at 933.90 / 32.44 tok/s. None of those is this page-needle sum.

## Corrections

Later finds are appended here. The sections above stay as committed.
