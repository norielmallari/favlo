# Qwen4-35B-A3B — architecture

As-built detail for the `qwen4_35b_a3b` pipeline. [README.md](README.md) is the summary.

The design report is Qwen Team, *On the Design of Qwen3.8-Next Architecture* (arXiv:2608.30320). The checkpoint card is [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## Record

`layout` 1 stores four sequential files plus the n-gram table.

- `resident.bin` stores the language weights, each tensor 128-byte aligned. An fp8 projection is the E4M3 codes and then one E8M0 scale per 32 values along K. The token embedding, the shared-expert gate, the indexer, and the vectors stay fp16. Open `pread`s the file in 8 MiB chunks into one shared span.
- `experts/images.bin` is every routed expert, layer order then the MTP block, expert 0 through 255. An fp4 image is the gate-up plane then the down plane, codes then E8M0 scales. An fp8 image is the same order. `widths.bin` is one byte per expert, 4 or 8. `offsets.bin` is the byte offset of that image. Open `pread`s `images.bin` the same way and indexes it with those offsets.
- `ngram.bin` is one fp8 row of 128 values and its 4 scale bytes, stride 132. It is not mapped at open. A request reads each row at its own offset.
- `vision.bin` and `mtp.bin` use the resident alignment and are `pread` when a request uses that file.
- `--expert-fp8 20` promotes `floor(20 * experts / 100)` experts, the ones with the largest fp4 relative RMS. The score is the max of the gate-up and down planes.

## Forward

The text forward is Metal. Its command queue is the shared residency queue, so the weight heaps stay wired. Prefill walks the prompt in chunks of 2048. A chunk's fp8 projections are NAX `matmul2d`, and the routed experts are grouped so each expert image is one tile. Each group is gathered on device into its own rows, and the eight weights sum in float, before that command buffer commits. Decode reads four fp8 rows in one simdgroup, with the eight routed experts in one grid. The vocabulary projection is that GEMV into float, and prefill runs it for the last token only. Decode attention is one simdgroup per head over the half cache, the same score as the prefill grid. Each token copies its embedding into the four hyper-connection streams.

A layer norms the four streams in one grid, mixes them, runs Gated DeltaNet or QSA, and writes the update back with scales from the normalized streams. Gated DeltaNet keeps one state row in a simdgroup and applies the chunk in order. QSA normalizes and rotates the chunk in one grid, stores it into the half cache, and scores every query in that chunk in one grid. The router writes the top 8 ids and the softmax weights on device. Layer index 1 reads its n-gram rows at their own offsets, restores them on device, and adds that embedding before the mix.

Instructions on the request are a system message. A web_search tool runs before the prompt, and that call is the first output item. Sampling follows the checkpoint card. Thinking uses temperature 1.0, top-p 0.95, top-k 20, and no presence penalty. Instruct uses temperature 0.7, top-p 0.8, top-k 20, and presence penalty 1.5. A request sampling field replaces the card value, including temperature 0. The hyper-connection inject scales stay on device. An image expands to image-pad tokens, the vision tower writes one merged row over each of those embeddings, and a repeat of the same bytes is read from the vision cache.
