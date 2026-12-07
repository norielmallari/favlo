# Qwen4-35B-A3B

Summary for the `qwen4_35b_a3b` language pipeline. The packed record and the `pread` open are in [ARCHITECTURE.md](ARCHITECTURE.md).

- The official checkpoint is [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), under the Apache License, Version 2.0.
- `quantize --src <snapshot> --expert-fp8 20` writes `~/.favlo/models/<snapshot>-fp8-e20` and registers the alias `qwen4_35b_a3b`. `--promote firing` with `--firing <log>` keeps the same count and stores the most-hit experts as fp8. `--output` names the folder.
- Routed experts are fp4 except that share. The default share is the highest fp4 restoration error. A firing pack uses total prefill and decode hits instead, and an equal count keeps the lower layer, then the lower expert index. The n-gram table is fp8. Language projections are fp8, one E8M0 scale per 32 values along K. The token embedding, the shared-expert gate, the indexer, and the remaining vectors stay fp16.
- `resident.bin` and `experts/images.bin` are opened with one forward `pread` of 8 MiB chunks into shared memory, and that open reports a load row. `ngram.bin` stays on SSD. A request reads the rows its token ids name, and rows that still fit after the full key cache is reserved stay in a host cache. `vision.bin` and `mtp.bin` are read when the request needs them, each with its own load row.
- The served context window is 131072 tokens. The half cache opens at 4096 and grows by 4096 until a prompt fits in that window. A bare id uses the thinking card. Reasoning effort is xhigh, high, low, or off, and high is the default. Bandwidths and isolated kernel times are in [ceilings.md](ceilings.md).
- The vision coding agent on the thinking card, and the later instruct run, are recorded in [research/coding-agent-half.md](research/coding-agent-half.md). The vision coding agent with MTP on is recorded in [research/coding-agent-mtp-half.md](research/coding-agent-mtp-half.md). The text coding agent on the thinking card is recorded in [research/coding-text-half.md](research/coding-text-half.md), the instruct file agent is recorded in [research/file-agent-half.md](research/file-agent-half.md), and the instruct synthetic prompt is recorded in [research/synthetic-prompt-half.md](research/synthetic-prompt-half.md). A prefix file stores the filled key/value planes, the Gated DeltaNet state, the convolution state, and the n-gram history. It is written after the reply, so the copy and the fsync stay outside prefill and decode. An exact-length file is refused, and the next prompt prefills only the suffix. Decode reports each token as it is kept.

```bash
uv run favlo --qwen4_35b_a3b quantize --src <snapshot> --expert-fp8 20
uv run favlo --qwen4_35b_a3b quantize --src <snapshot> --output ~/.favlo/models/<name> --expert-fp8 50 --promote firing --firing ~/.favlo/telemetry/<folder>/firing.sqlite
```
