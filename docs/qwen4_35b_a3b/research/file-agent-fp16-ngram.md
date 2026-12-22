# File agent, fp16 n-gram

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one file-agent run on the fp8-e50 pack after the n-gram table moved to fp16. It is a recorded run, not a format bound.

## Remainder

- On an M5 Pro with 48 GB, the fp8-e50 pack with an fp16 n-gram table, `half` keys and values, and MTP off passed the file agent with thinking off at 658.99 tok/s prefill and 35.20 tok/s decode.
- The last prompt was 71473 tokens. The prefill sum is 92536 tokens in 140.42 s. The decode sum is 578 tokens in 16.42 s.
- A search on 22 December 2026 did not find that table.

## Predecessors

- Method. The file agent reads shared package sources until the prompt reaches 65536 tokens, unloads the model after the first turn, and requires a later request to load the prefix from disk. Exit 0 is that target and that reload. Which files were read is not the result.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. The same agent on the GPTQ-FOEM fp4 expert pack with `half` keys and values recorded 740.84 tok/s prefill and 36.37 tok/s decode. That row is [file-agent-fp4.md](file-agent-fp4.md).
- Rate. [An oMLX oQ4e row on a 20-core M5 Pro with 48 GB](https://omlx.ai/benchmarks/performance/pno663f1) reports 3160 tok/s prefill and 89.1 tok/s generation at 64k, with MTP on.
- Rate. [Splash 1.8.0 on a 16-core M5 Pro with 48 GB](https://github.com/incoai/splash/issues/1142) reports about 2300 tok/s prefill at 32K for UD-Q4_K_M with a draft model.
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
uv run python -m favlo.smoke_lock attach --pipeline qwen4_35b_a3b --command file-agent -- uv run python -m harness --model qwen4_35b_a3b
```

The harness prints each request, then the summed prefill and decode lines.

## Table

The packed folder is the fp8-e50 pack. The n-gram table is fp16. Language projections are fp8, including `linear_attn.in_proj_qkv`, `linear_attn.in_proj_z`, and `linear_attn.out_proj`. `self_attn.o_proj` is fp16. Of the routed experts, including the MTP block, 5248 are fp8 and 5248 are fp4. Keys and values are `half`.

| Plane | MTP | Thinking | Result | Prefill | Decode |
|---|---|---|---|---|---|
| half | off | off | pass | 658.99 tok/s (92536 tok in 140.42 s) | 35.20 tok/s (578 tok in 16.42 s) |

## Search

- 22 December 2026.
- Queries: "Qwen4-35B-A3B M5 Pro 48GB file agent 64k prefill tok/s", and "Qwen4-35B-A3B M5 Pro 48GB 64k prefill tok/s".
- The hits were other protocols, including about 3160 tok/s prefill and 89.1 tok/s generation at 64k on oMLX with MTP on, and about 2300 tok/s prefill at 32K on Splash. None of those is this file-agent sum.

## Corrections

Later finds are appended here. The sections above stay as committed.
