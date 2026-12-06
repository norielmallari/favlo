# Qwen4-35B-A3B — architecture

As-built detail for the `qwen4_35b_a3b` pipeline. [README.md](README.md) is the summary.

The design report is Qwen Team, *On the Design of Qwen3.8-Next Architecture* (arXiv:2608.30320). The checkpoint card is [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## Record

`layout` 1 stores four sequential files plus the n-gram table.

- `resident.bin` stores the language weights, each tensor 128-byte aligned. An fp8 projection is the E4M3 codes and then one E8M0 scale per 32 values along K. The token embedding, the shared-expert gate, the indexer, and the vectors stay fp16. Open `pread`s the file in 8 MiB chunks into one shared span.
- `experts/images.bin` is every routed expert, layer order then the MTP block, expert 0 through 255. An fp4 image is the gate-up plane then the down plane, codes then E8M0 scales. An fp8 image is the same order. `widths.bin` is one byte per expert, 4 or 8. `offsets.bin` is the byte offset of that image. Open `pread`s `images.bin` the same way and indexes it with those offsets.
- `ngram.bin` is one fp8 row of 128 values and its 4 scale bytes, stride 132. It is not mapped at open. A request reads each missing row at its own offset, with read-ahead off, and a host cache keeps rows that still fit after the full key cache is reserved.
- `vision.bin` and `mtp.bin` use the resident alignment and are `pread` when a request uses that file.
- `--expert-fp8 20` promotes `floor(20 * experts / 100)` experts, the ones with the largest fp4 relative RMS. The score is the max of the gate-up and down planes.

## Forward

Kernel and bandwidth ceilings for this forward are in [ceilings.md](ceilings.md). The text forward is Metal. Its command queue is the shared residency queue, so the weight heaps stay wired. Prefill walks the prompt in chunks of 2048. A chunk's fp8 projections are NAX `matmul2d`. The routed experts are one grid that walks the first-seen order, gathers each group, and sums the eight weights in float. That command buffer stays in flight while the host encodes the next layer. Decode reads an fp8 matrix of K 8192 and at most 256 rows as split-K tiles, and a wider fp8 matrix as four rows in one simdgroup. The eight routed experts are one grid. The vocabulary projection is that GEMV into float, and prefill runs it for the last token only. Decode attention splits the half cache into 256-key slices, loads each key once for the eight query heads on that key/value head, and combines the partial softmax. Prefill still scores every query in the chunk with one simdgroup per head. Each token copies its embedding into the four hyper-connection streams.

A layer norms the four streams in one grid, mixes them, runs Gated DeltaNet or QSA, and writes the update back with scales from the normalized streams. Gated DeltaNet keeps one state row in a simdgroup and applies the chunk in order. QSA normalizes and rotates the chunk in one grid, stores it into the half cache, and scores every query in that chunk in one grid. That cache opens at 4096 tokens and grows by 4096, up to 131072, when the prompt or the next token needs the room. A prompt past that window, or past the memory budget, is refused. The router writes the top 8 ids and the softmax weights on device. Each used expert's 32-by-128 gate and down tiles run together as NAX ``matmul2d``, and SwiGLU is the row kernel between them. The scatter still adds experts in first-seen order. The n-gram read for layer 1 starts before the chunk's first layer, and that layer restores the rows on device before the mix.

Instructions on the request are a system message. A web_search tool runs before the prompt, and that call is the first output item. Sampling follows the checkpoint card. The draw is committed, the next token's first layer is queued behind it, and the host then waits for the draw. Thinking uses temperature 1.0, top-p 0.95, top-k 20, and no presence penalty. Instruct uses temperature 0.7, top-p 0.8, top-k 20, and presence penalty 1.5. A request sampling field replaces the card value, including temperature 0. ``favlo:fill_decode`` keeps sampling until the token cap. A streamed turn sends each newly decoded suffix before the next token is sampled, and a tool call leaves as argument fragments that join to the JSON on the finished call. The hyper-connection inject scales stay on device. An image expands to image-pad tokens. The vision file is read for that tower, the tower writes one merged row over each of those embeddings, and the file is released. A repeat of the same bytes is read from the vision cache.
