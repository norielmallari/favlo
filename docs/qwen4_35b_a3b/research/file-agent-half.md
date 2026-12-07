# File agent, half cache

Measurement note for the `qwen4_35b_a3b` pipeline. The serving contract is [../ARCHITECTURE.md](../ARCHITECTURE.md). This file records one file-agent run. It is a recorded run, not a format bound.

## Remainder

- On an M5 Pro with 48 GB, the fp8-e20 pack with `half` keys and values and MTP off passed the file agent with thinking off at 690.52 tok/s prefill and 31.94 tok/s decode.
- The last prompt was 68017 tokens. The prefill sum is 86129 tokens in 124.73 s. The decode sum is 928 tokens in 29.05 s.
- A search on 7 December 2026 did not find that table.

## Predecessors

- Method. The file agent reads shared package sources until the prompt reaches 65536 tokens, unloads the model after the first turn, and requires a later request to load the prefix from disk. Exit 0 is that target and that reload. Which files were read is not the result.
- Model. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) reports DeepSWE 61.8, NL2Repo 51.7, and Terminal-Bench 21.2. Those scores are not this harness rate.
- Rate. [An MLX 4-bit text run on an M5 Pro with 64 GB](https://github.com/pratikgx/local-ai-field-notes/blob/main/notes/2026-12-04-qwen4-35b-a3b-round2.md) reports 1554 tok/s prefill and 64.2 tok/s decode at 512 tokens, and 1818 tok/s prefill and 60.3 tok/s decode at 32K, with 256 generated tokens.
- Rate. [An oMLX oQ4e row on an M5 Pro with 64 GB](https://omlx.ai/benchmarks/performance/tu96ugx7) reports 3234 tok/s prefill and 79.1 tok/s generation at 64k, with MTP on.
- Rate. [A two-GPU llama.cpp row](https://github.com/kr4ckhe4d/local-llm-benchmarks) reports 2241 tok/s prefill and 71 tok/s decode with 124K tokens filled for UD-Q6_K_XL with MTP on.
- Rate. None of them is this `half` file-agent table with MTP off.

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

The packed folder is `<snapshot>-fp8-e20`. Language projections are fp8. Of the routed experts, including the MTP block, 2099 are fp8 and 8397 are fp4. Keys and values are `half`.

| Thinking | Vision | Result | Prefill | Decode |
|---|---|---|---|---|
| off | off | pass | 690.52 tok/s (86129 tok in 124.73 s) | 31.94 tok/s (928 tok in 29.05 s) |

## Search

- 7 December 2026.
- Queries: "690.52 OR 31.94 Qwen4-35B-A3B file agent OR prefill tok/s 86129", "Qwen4-35B-A3B M5 Pro long context prefill tok/s 65536", and "690.52 OR 31.94 Qwen4-35B-A3B tok/s".
- The predecessors in this note are the overlaps those queries returned.
- The search did not find 690.52 or 31.94 in those sources.

## Corrections

Later finds are appended here. The sections above stay as committed.
