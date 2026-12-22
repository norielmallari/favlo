# File agent, fp4 experts and fp8 keys and values

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one file-agent run on the all-fp4 expert pack with `self_attn.o_proj` in fp8 and `fp8_e4m3` keys and values. It is a recorded run, not a format bound. The earlier pack, with `half` keys and values, is [file-agent-fp4.md](file-agent-fp4.md).

## Remainder

- On an M5 Pro with 48 GB, the GPTQ-FOEM fp4 expert pack with fp8 `self_attn.o_proj`, `fp8_e4m3` keys and values, and MTP off passed the file agent with thinking off at 695.12 tok/s prefill and 39.36 tok/s decode.
- The last prompt was 72106 tokens. The prefill sum is 93507 tokens in 134.52 s. The decode sum is 806 tokens in 20.48 s.
- A search on 22 December 2026 did not find that table.

## Predecessors

- Method. The file agent reads shared package sources until the prompt reaches 65536 tokens, unloads the model after the first turn, and requires a later request to load the prefix from disk. Exit 0 is that target and that reload. Which files were read is not the result.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. [An oMLX 4-bit row on a 20-core M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/6pq9ebro) reports 3308 tok/s prefill and 98.9 tok/s generation at 64k.
- Rate. [Splash 1.8.0 on a 16-core M5 Pro with 48 GB](https://github.com/incoai/splash/issues/1142) reports about 2300 tok/s prefill at 32K and about 150 tok/s single-lane coding decode for UD-Q4_K_M with a draft model.
- Rate. None of them is this file-agent sum with MTP off.

## Rule

- MTP is off.
- Thinking off uses the instruct card and `reasoning.effort` `none`.
- The banner prints `thinking off`.
- Exit 0 means the prompt reached 65536 tokens and a later request loaded the prefix from disk.
- The prefill sum adds every request's prefill tokens and those clocks. A cache hit counts only its suffix.
- The decode sum adds every request's kept tokens and those clocks.
- `store` is off and `preserve_thinking` is off.
- A banner that prints `thinking on` is a different row.

## Command

```text
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b_fp4 --command file -- uv run python -m harness --model qwen4_35b_a3b_fp4 --thinking off
```

The harness prints each request, then the summed prefill and decode lines.

## Table

The packed folder is the all-fp4 expert pack. Language projections are fp8, including `self_attn.o_proj`. Of the routed experts, including the MTP block, 0 are fp8 and 10496 are fp4. The fp4 expert images were rewritten with GPTQ and FOEM. Keys and values are `fp8_e4m3`.

| Plane | MTP | Thinking | Result | Prefill | Decode |
|---|---|---|---|---|---|
| fp8_e4m3 | off | off | pass | 695.12 tok/s (93507 tok in 134.52 s) | 39.36 tok/s (806 tok in 20.48 s) |

## Search

- 22 December 2026.
- Queries: "Qwen4-35B-A3B M5 Pro 48GB 64k prefill tok/s file agent", and "Qwen4-35B-A3B M5 Pro 48 GB 700 tok/s prefill 39 tok/s decode".
- The hits were other protocols, including about 3308 tok/s prefill and 98.9 tok/s generation at 64k on oMLX, and about 2300 tok/s prefill at 32K on Splash. None of those is this file-agent sum.

## Corrections

Later finds are appended here. The sections above stay as committed.
