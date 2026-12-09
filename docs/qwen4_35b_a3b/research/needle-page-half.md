# Page needle, half cache

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one page-mode needle run on `half`. It is a recorded run, not a format bound. Page mode is a long-transcript rate. It is not a retrieval claim.

## Remainder

On an M5 Pro with 48 GB, the fp8-e50 pack with `half` keys and values and MTP off passed a 65536-token page needle at depth 0.5 with thinking off. Prefill summed to 933.90 tok/s and decode summed to 32.44 tok/s. A search on 8 December 2026 did not find that pair.

## Predecessors

- Method. [Hsieh et al., RULER](https://arxiv.org/abs/2404.06654) and [Kamradt's needle](https://github.com/gkamradt/LLMTest_NeedleInAHaystack) plant a fact in one prompt. This harness pages `haystack.txt` with `read_file` until a window shows the magic-number line, then replies. A pass needs the number and a read of that line. The number may sit in the newest window.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this page-needle rate.
- Task score. [An RTX 5060 Ti llama-server note](https://njannasch.dev/snippets/qwen-4-35b-a3b-mtp-5060ti/) reports 3/3 needle recall at a 60K context with 1733 tok/s prefill and 81.7 tok/s decode. [A DGX Spark recipe](https://github.com/sxuff/qwen4-35b-a3b-single-spark) reports 3/3 needle retrieval past 275K tokens. [An RTX 5090 recipe](https://github.com/B0dre/qwen4-35b-a3b-single-5090) reports an exact 505452-token needle. Those scores are not this paging protocol and not this plane.
- Rate. [An oMLX row on an M5 Ultra](https://omlx.ai/benchmarks/performance/r2alur9x) reports 10808 tok/s prefill and 231.3 tok/s generation at 64K with MTP on. None of those runs is this page-needle sum on an M5 Pro with 48 GB.

## Rule

`--mode page` is the default. Thinking is off. MTP is off. The banner also prints depth 3; that depth is unused while MTP is off. Seed is 0. Depth is 0.5. The loaded plane is `half`.

The file is replayed inside tool results, so the finished transcript has to fit the 131072-token served window. This run closed at 45911 prompt tokens over five requests.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command needle -- uv run python -m harness.needle --model qwen4_35b_a3b --tokens 65536 --depth 0.5 --mtp off --thinking off --mode page
```

The banner prints the loaded plane, MTP, thinking, and the mode.

## Table

The packed folder is the fp8-e50 pack. Language projections are fp8. Of the routed experts, including the MTP block, 5248 are fp8 and 5248 are fp4. Keys and values are `half`.

| Plane | Tokens | Depth | MTP | Thinking | Result | Prefill | Decode |
|---|---:|---:|---|---|---|---|---|
| half | 65536 | 0.5 | off | off | pass | 933.90 tok/s (45761 tok in 49.00 s) | 32.44 tok/s (157 tok in 4.84 s) |

## Search

- 8 December 2026.
- Queries: "933.90 OR 32.44 Qwen4-35B-A3B needle OR passkey 65536 tok/s" and "Qwen4-35B-A3B needle-in-a-haystack 64k NIAH RULER M5 Pro".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find 933.90 and 32.44 in those sources.

## Corrections

Later finds are appended here. The sections above stay as committed.

The same page needle with `--thinking on` passed on 8 December 2026. The banner printed `kv half`, `mtp off`, `thinking on`, and `mode page`. It closed at 45976 prompt tokens over five requests. Prefill summed to 719.43 tok/s (45756 tok in 63.60 s) and decode summed to 29.34 tok/s (252 tok in 8.59 s). The command is the one above with `--thinking on`. A search the same day for 719.43 and 29.34 did not find that pair. The overlaps were other machines, including about 34 tok/s decode on a DGX Spark with thinking off and needle passes on an RTX 5090.
