# Coding agent, fp4 experts

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records the coding-agent matrix on the all-fp4 expert pack with `half` keys and values and MTP off. It is a recorded run, not a format bound.

## Remainder

On an M5 Pro with 48 GB, the GPTQ-FOEM fp4 expert pack with `half` keys and values and MTP off passed the text coding agent at 1113.08 tok/s prefill and 44.12 tok/s decode on the thinking card, and at 980.31 tok/s prefill and 43.71 tok/s decode on the instruct card. The vision cells passed at 1400.93 / 44.69 tok/s on the thinking card and 682.05 / 44.54 tok/s on the instruct card. A search on 17 December 2026 did not find that table.

## Predecessors

- Method. The ledger writes `ledger.py` through the coding tools, then checks the chat contract. Exit 0 requires `collect` to return 6, 0, and -6. Which tools were called is not the result.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. [Splash 1.8.0 on a 16-core M5 Pro with 48 GB](https://github.com/incoai/splash/issues/1142) reports about 2540 tok/s prefill at 2K and about 150 tok/s single-lane coding decode for UD-Q4_K_M with a draft model.
- Rate. [An oMLX 4-bit row on a 16-core M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/ahbhh55s) reports 2697 tok/s prefill and 78.8 tok/s generation at 64k. None of those runs is this coding-agent sum.

## Rule

MTP is off. The banner also prints depth 3; that depth is unused while MTP is off. Store is off. Preserve-thinking is off. The loaded plane is `half`. Vision on sends the horse still as the first chat. The summed prefill is the uncached suffix.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b_fp4 --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b_fp4 --thinking off --store off --preserve-thinking off
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b_fp4 --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b_fp4 --thinking on --store off --preserve-thinking off
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b_fp4 --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b_fp4 --vision --thinking off --store off --preserve-thinking off
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b_fp4 --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b_fp4 --vision --thinking on --store off --preserve-thinking off
```

The banner prints the loaded plane, MTP, thinking, and vision.

## Table

The packed folder is the all-fp4 expert pack. Language projections are fp8, except `self_attn.o_proj` and `linear_attn.out_proj`, which are fp16. Of the routed experts, including the MTP block, 0 are fp8 and 10496 are fp4. The fp4 expert images were rewritten with GPTQ and FOEM. Keys and values are `half`.

| Plane | MTP | Thinking | Vision | Result | Prefill | Decode |
|---|---|---|---|---|---|---|
| half | off | on | off | pass | 1113.08 tok/s (2638 tok in 2.37 s) | 44.12 tok/s (983 tok in 22.28 s) |
| half | off | off | off | pass | 980.31 tok/s (2539 tok in 2.59 s) | 43.71 tok/s (525 tok in 12.01 s) |
| half | off | on | on | pass | 1400.93 tok/s (1513 tok in 1.08 s) | 44.69 tok/s (391 tok in 8.75 s) |
| half | off | off | on | pass | 682.05 tok/s (266 tok in 0.39 s) | 44.54 tok/s (106 tok in 2.38 s) |

## Search

- 17 December 2026.
- Queries: "Qwen4-35B-A3B M5 Pro 48GB coding agent tok/s prefill decode", and "Qwen4-35B-A3B M5 Pro 48 GB 1100 tok/s prefill 44 tok/s decode".
- The hits were other protocols, including about 2540 tok/s prefill at 2K and about 150 tok/s coding decode on Splash, and about 2697 tok/s prefill and 78.8 tok/s generation at 64k on oMLX. None of those is this table.

## Corrections

Later finds are appended here. The sections above stay as committed.

The same matrix with `--preserve-thinking on` also passed on 17 December 2026. Text thinking off was 991.80 tok/s (2539 tok in 2.56 s) and 44.57 tok/s (525 tok in 11.78 s). Text thinking on was 1108.40 tok/s (2638 tok in 2.38 s) and 44.32 tok/s (983 tok in 22.18 s). Vision thinking off was 700.00 tok/s (266 tok in 0.38 s) and 44.17 tok/s (106 tok in 2.40 s). Vision thinking on was 628.57 tok/s (264 tok in 0.42 s) and 44.66 tok/s (431 tok in 9.65 s).

The store cell, vision on, thinking off, and preserve-thinking off, passed at 700.00 tok/s (266 tok in 0.38 s) and 44.17 tok/s (106 tok in 2.40 s).
