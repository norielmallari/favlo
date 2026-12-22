# Coding agent, fp16 n-gram

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records the coding-agent matrix on the fp8-e50 pack after the n-gram table moved to fp16, with `half` keys and values and MTP off. It is a recorded run, not a format bound.

## Remainder

On an M5 Pro with 48 GB, the fp8-e50 pack with an fp16 n-gram table, `half` keys and values, and MTP off passed the text coding agent at 775.38 tok/s prefill and 45.05 tok/s decode on the thinking card, and at 751.35 tok/s prefill and 46.61 tok/s decode on the instruct card. The vision cells passed at 1309.71 / 44.54 tok/s on the thinking card and 633.33 / 43.67 tok/s on the instruct card. A search on 22 December 2026 did not find that table.

## Predecessors

- Method. The ledger writes `ledger.py` through the coding tools, then checks the chat contract. Exit 0 requires `collect` to return 6, 0, and -6. Which tools were called is not the result.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. The same agent on the GPTQ-FOEM fp4 expert pack with `half` keys and values recorded 1113.08 tok/s prefill and 44.12 tok/s decode on the text thinking card. That row is [coding-agent-fp4.md](coding-agent-fp4.md).
- Rate. [Splash 1.8.0 on a 16-core M5 Pro with 48 GB](https://github.com/incoai/splash/issues/1142) reports about 2540 tok/s prefill at 2K and about 150 tok/s single-lane coding decode for UD-Q4_K_M with a draft model.
- Rate. [A 20-core M5 Pro coding-agent note with 48 GB](https://github.com/vanmeegen/mac-local-coding-agent) reports 129 to 140 tok/s decode on 512-token codegen for Splash 4-bit. None of those runs is this coding-agent sum.

## Rule

MTP is off. The banner also prints depth 3; that depth is unused while MTP is off. Store is off. Preserve-thinking is off. The loaded plane is `half`. Vision on sends the horse still as the first chat. The summed prefill is the uncached suffix.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b --thinking off --store off --preserve-thinking off
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b --thinking on --store off --preserve-thinking off
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b --vision --thinking off --store off --preserve-thinking off
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b --vision --thinking on --store off --preserve-thinking off
```

The banner prints the loaded plane, MTP, thinking, and vision.

## Table

The packed folder is the fp8-e50 pack. The n-gram table is fp16. Language projections are fp8, including `linear_attn.in_proj_qkv`, `linear_attn.in_proj_z`, and `linear_attn.out_proj`. `self_attn.o_proj` is fp16. Of the routed experts, including the MTP block, 5248 are fp8 and 5248 are fp4. Keys and values are `half`.

| Plane | MTP | Thinking | Vision | Result | Prefill | Decode |
|---|---|---|---|---|---|---|
| half | off | on | off | pass | 775.38 tok/s (2520 tok in 3.25 s) | 45.05 tok/s (692 tok in 15.36 s) |
| half | off | off | off | pass | 751.35 tok/s (2502 tok in 3.33 s) | 46.61 tok/s (357 tok in 7.66 s) |
| half | off | on | on | pass | 1309.71 tok/s (1349 tok in 1.03 s) | 44.54 tok/s (261 tok in 5.86 s) |
| half | off | off | on | pass | 633.33 tok/s (266 tok in 0.42 s) | 43.67 tok/s (69 tok in 1.58 s) |

## Search

- 22 December 2026.
- Queries: "Qwen4-35B-A3B coding agent M5 Pro prefill decode tok/s", and "Qwen4-35B-A3B Splash M5 Pro coding decode tok/s".
- The hits were other protocols, including about 2540 tok/s prefill at 2K and about 150 tok/s coding decode on Splash, and 129 to 140 tok/s decode on 512-token codegen. None of those is this table.

## Corrections

Later finds are appended here. The sections above stay as committed.

The same matrix with `--preserve-thinking on` also passed on 22 December 2026. Text thinking off was 950.56 tok/s (2538 tok in 2.67 s) and 47.00 tok/s (415 tok in 8.83 s). Text thinking on was 1022.27 tok/s (2525 tok in 2.47 s) and 45.69 tok/s (593 tok in 12.98 s). Vision thinking off was 633.33 tok/s (266 tok in 0.42 s) and 42.62 tok/s (26 tok in 0.61 s). Vision thinking on was 613.95 tok/s (264 tok in 0.43 s) and 44.79 tok/s (262 tok in 5.85 s).

The store cell, vision on, thinking off, and preserve-thinking off, passed at 633.33 tok/s (266 tok in 0.42 s) and 44.09 tok/s (97 tok in 2.20 s).
