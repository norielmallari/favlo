# Coding agent, fp8 key cache

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one vision coding-agent run on `fp8_e4m3` with MTP off. It is a recorded run, not a format bound.

## Remainder

On an M5 Pro with 48 GB, the fp8-e50 pack with `fp8_e4m3` keys and values and MTP off passed the vision coding agent on the instruct card at 618.60 tok/s prefill and 40.59 tok/s decode. A search on 17 December 2026 did not find that pair.

## Predecessors

- Method. The ledger writes `ledger.py` through the coding tools, then checks the chat contract. Exit 0 requires `collect` to return 6, 0, and -6. Which tools were called is not the result.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. The same agent on the fp8-e20 pack with `half` keys and values recorded 1149.66 tok/s prefill and 42.73 tok/s decode on the thinking card. That row is [coding-agent-half.md](coding-agent-half.md).
- Rate. [Splash 1.8.0 on a 16-core M5 Pro with 48 GB](https://github.com/incoai/splash/issues/1142) reports about 2540 tok/s prefill at 2K and about 150 tok/s single-lane coding decode for UD-Q4_K_M. [An oMLX 4-bit row on a 20-core M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/9ymlj9tc) reports 2865 tok/s prefill and 84.0 tok/s generation at 4k.

## Rule

MTP is off. The banner also prints depth 3; that depth is unused while MTP is off. Thinking is off, so the request uses the instruct card. Vision is on. Store is off. Preserve-thinking is off. The loaded plane is `fp8_e4m3`. The still is the first chat. The ledger is the next chat on that session. The summed prefill is the uncached suffix.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b --vision --thinking off --store off --preserve-thinking off
```

The banner prints the loaded plane, MTP, thinking, and vision.

## Table

The packed folder is the fp8-e50 pack. Language projections are fp8, except `self_attn.o_proj` and `linear_attn.out_proj`, which are fp16. Of the routed experts, 5248 are fp8 and 5248 are fp4. Keys and values are `fp8_e4m3`.

| Plane | MTP | Thinking | Vision | Result | Prefill | Decode |
|---|---|---|---|---|---|---|
| fp8_e4m3 | off | off | on | pass | 618.60 tok/s (266 tok in 0.43 s) | 40.59 tok/s (123 tok in 3.03 s) |

## Search

- 17 December 2026.
- Queries: "Qwen4-35B-A3B M5 Pro 48GB vision coding agent tok/s prefill decode", and "Qwen4-35B-A3B M5 Pro 48 GB coding 600 tok/s prefill 40 tok/s decode".
- The hits were other quants and other protocols, including about 2540 tok/s prefill at 2K and about 150 tok/s coding decode on Splash UD-Q4_K_M, about 2865 tok/s prefill and 84 tok/s decode at 4k on 4-bit oMLX, and this pack's `half` vision row at 1149.66 / 42.73 tok/s. None of those is this `fp8_e4m3` instruct vision pair.

## Corrections

Later finds are appended here. The sections above stay as committed.

The same agent with `--thinking on` passed on 17 December 2026. The banner printed `kv fp8_e4m3`, `mtp off`, `thinking on`, and `vision on`. Prefill summed to 1315.32 tok/s (1460 tok in 1.11 s) and decode summed to 39.03 tok/s (329 tok in 8.43 s). The command is the one above with `--thinking on`.

| Plane | MTP | Thinking | Vision | Result | Prefill | Decode |
|---|---|---|---|---|---|---|
| fp8_e4m3 | off | on | on | pass | 1315.32 tok/s (1460 tok in 1.11 s) | 39.03 tok/s (329 tok in 8.43 s) |

A search the same day for Qwen4-35B-A3B on an M5 Pro with 48 GB, thinking on, prefill around 1300 tok/s and decode around 39 tok/s, did not find this pair. The overlaps were other quants, including about 1663 tok/s prefill and 139.9 tok/s decode with thinking on, about 150 tok/s coding decode on Splash UD-Q4_K_M, and the `half` vision thinking row at 1149.66 / 42.73 tok/s.
