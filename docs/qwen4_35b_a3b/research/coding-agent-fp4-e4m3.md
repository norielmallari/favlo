# Coding agent, fp4 experts and fp8 keys and values

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records the coding-agent matrix on the all-fp4 expert pack with `self_attn.o_proj` in fp8 and `fp8_e4m3` keys and values, MTP off. It is a recorded run, not a format bound. The earlier pack, with `half` keys and values, is [coding-agent-fp4.md](coding-agent-fp4.md).

## Remainder

On an M5 Pro with 48 GB, the GPTQ-FOEM fp4 expert pack with fp8 `self_attn.o_proj`, `fp8_e4m3` keys and values, and MTP off passed the text coding agent at 852.73 tok/s prefill and 51.44 tok/s decode on the thinking card, and at 902.93 tok/s prefill and 51.08 tok/s decode on the instruct card. The vision cells passed at 1240.00 / 49.63 tok/s on the thinking card and 565.96 / 51.38 tok/s on the instruct card. A search on 22 December 2026 did not find that table.

## Predecessors

- Method. The ledger writes `ledger.py` through the coding tools, then checks the chat contract. Exit 0 requires `collect` to return 6, 0, and -6. Which tools were called is not the result.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. [Splash 1.8.0 on a 16-core M5 Pro with 48 GB](https://github.com/incoai/splash/issues/1142) reports about 2540 tok/s prefill at 2K and about 150 tok/s single-lane coding decode for UD-Q4_K_M with a draft model.
- Rate. [An oMLX 4-bit row on a 16-core M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/ahbhh55s) reports 2697 tok/s prefill and 78.8 tok/s generation at 64k. None of those runs is this coding-agent sum.

## Rule

MTP is off. The banner also prints depth 3; that depth is unused while MTP is off. Store is off. Preserve-thinking is off. The loaded plane is `fp8_e4m3`. Vision on sends the horse still as the first chat. The summed prefill is the uncached suffix.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b_fp4 --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b_fp4 --thinking off --store off --preserve-thinking off
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b_fp4 --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b_fp4 --thinking on --store off --preserve-thinking off
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b_fp4 --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b_fp4 --vision --thinking off --store off --preserve-thinking off
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b_fp4 --command coding -- uv run python -m harness.coding --model qwen4_35b_a3b_fp4 --vision --thinking on --store off --preserve-thinking off
```

The banner prints the loaded plane, MTP, thinking, and vision.

## Table

The packed folder is the all-fp4 expert pack. Language projections are fp8, including `self_attn.o_proj`. Of the routed experts, including the MTP block, 0 are fp8 and 10496 are fp4. The fp4 expert images were rewritten with GPTQ and FOEM. Keys and values are `fp8_e4m3`.

| Plane | MTP | Thinking | Vision | Result | Prefill | Decode |
|---|---|---|---|---|---|---|
| fp8_e4m3 | off | on | off | pass | 852.73 tok/s (2652 tok in 3.11 s) | 51.44 tok/s (820 tok in 15.94 s) |
| fp8_e4m3 | off | off | off | pass | 902.93 tok/s (3079 tok in 3.41 s) | 51.08 tok/s (731 tok in 14.31 s) |
| fp8_e4m3 | off | on | on | pass | 1240.00 tok/s (1612 tok in 1.30 s) | 49.63 tok/s (464 tok in 9.35 s) |
| fp8_e4m3 | off | off | on | pass | 565.96 tok/s (266 tok in 0.47 s) | 51.38 tok/s (93 tok in 1.81 s) |

## Search

- 22 December 2026.
- Queries: "Qwen4-35B-A3B M5 Pro 48GB coding agent tok/s prefill decode", and "Qwen4-35B-A3B M5 Pro 48 GB 850 tok/s prefill 51 tok/s decode".
- The hits were other protocols, including about 2540 tok/s prefill at 2K and about 150 tok/s coding decode on Splash, and about 2697 tok/s prefill and 78.8 tok/s generation at 64k on oMLX. None of those is this table.

## Corrections

Later finds are appended here. The sections above stay as committed.
