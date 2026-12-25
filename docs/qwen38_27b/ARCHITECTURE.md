# Qwen3.8-27B — architecture

As-built detail for the `qwen38_27b` pipeline. [README.md](README.md) is the summary. The process contract is [../../ARCHITECTURE.md](../../ARCHITECTURE.md). This directory wins for this pipeline's records and kernels. Another pipeline does not edit it.

Download, pack, and the first chat are [README.md](README.md).

- `handle_responses` is the generation path.
- It reads a Responses body and writes a Response.
- The listener translates `POST /v1/chat/completions` into that body and writes the Response back as a chat completion.
- The sampler stays in this package.
- A streamed Responses call opens the event stream before prefill and writes reasoning and output deltas on the generation thread.
- Stream idle keepalive is the listener's SSE transport (same `sse-starlette` ping comments MAF AG-UI uses), not a pipeline tick.
- Clients reach this pipeline through `favlo serve`.
- `GET /v1/models` lists it once a record is registered.
- The `model` field on `POST /v1/responses` or `POST /v1/chat/completions` loads it.
- `download`, `quantize`, `mtp-half`, `delete`, `kernels`, `bf16`, `complete`, and `models` require `favlo --qwen38_27b`.
- That flag loads `qwen38_27b.portable`. `portable` is the serve entry. `metal41` is the Metal device it opens.
- The package does not import `qwen38_flash_next` or `qwen36_35b_a3b`.

- The official checkpoint is [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
- Those weights are under the Apache License, Version 2.0.

- Device spans come from the process memory manager.
- The serve process keeps the ledger.
- This runtime asks it for the budget at open and again before each prefill chunk.
- A larger answer raises the fit ceiling.
- A later dip does not shrink the live cache or the wired layers.
- A `--max-memory` cap is applied by that ledger, not by this package.
- `open_runtime` takes `owner`.
- Every span from that opening uses it.
- `close` sweeps that string.
- A command that omits `owner` mints one from this runtime's id.
- The fit still starts at a 2048-token chunk.

## Registry

- The row key in `~/.favlo/models/registry.json` is the packed folder, such as `Qwen3.8-27B-fp4`.
- The alias `qwen38_27b` is the public id and is not the key.
- Write the field on that folder and save.
- `set_model_mtp` and `set_alias` take the public id.
- A field marked open is copied when the pipeline process starts, so close the resident model after the write.
- The listener stays up.
- A field marked request is read from the file on that request.

```python
from favlo.registry import load_registry, save_registry, set_model_mtp

data = load_registry()
data["models"]["Qwen3.8-27B-fp4"]["kv_cache"] = "half"
save_registry(data)
set_model_mtp("qwen38_27b", enabled=True, depth=3)
```

```text
uv run python -c 'from favlo.smoke_lock import unload_model; unload_model()'
```

| Field | When | Values |
|---|---|---|
| `kv_cache` | open | `half` or `fp8_e4m3`. `f16` and `fp16` resolve to `half`. `e4m3` and `fp8` resolve to `fp8_e4m3`. Registration writes `half`. A missing key is read as `f16`, which opens as `half`. The plane layout is in the forward section. |
| `mtp` | request | `true` or `false`. Quantize and `models add` write `true` when the key is absent. A request `mtp` or `favlo:mtp` wins. |
| `mtp_depth` | request | An integer of 1 or more. A missing key is 3. Quantize and `models add` write 3 together with `mtp`. A request `mtp_depth` or `favlo:mtp_depth` wins. |
| `reasoning_effort` | open | `none`, `low`, `medium`, or `xhigh`. Registration writes `xhigh`. `minimal` becomes `low`. `high` and `max` become `xhigh`. `none` closes thinking. Any other resolved name opens it and is passed to the template. |
| `enable_thinking` | open | `true` or `false`. Registration writes `true`. Used when the request omits effort and the row omits `reasoning_effort`. |
| `default_variant` | open | `thinking` or `instruct`. Registration writes `thinking`. A bare id uses that card. The suffix does not open or close thinking. |
| `variants.thinking` | open | `temperature` 1.0, `top_p` 0.95, `top_k` 20, `presence_penalty` 0. Registration stores no `reasoning_effort` on this card. |
| `variants.instruct` | open | `temperature` 0.7, `top_p` 0.8, `top_k` 20, `presence_penalty` 1.5. Registration stores no `reasoning_effort` on this card. |
| `alias` | resolve | One name, with no colon and no slash, or `null`. `null` makes the folder the public id. |
| `context_length` | listing | A positive integer. Registration writes 131072. `GET /v1/models` lists it, and the usage prompt cap uses it when `max_prompt_tokens` is absent. The next completion reads the file. The served window stays 131072 in this package. |
| `max_prompt_tokens` | listing | A positive integer. The usage prompt cap. Registration leaves the key off. The next completion reads the file. The served window stays 131072. |
| `pipeline_default` | omitted model | `true` on one row of this pipeline. Enabling it clears the mark on the other rows of this pipeline. |

- A `reasoning_effort` stored on the selected card wins over the row field.
- Registration leaves both cards without that key. The row field is what an omitted request uses.
- A suffix stored on the row selects that card. A suffix the row does not store is an unknown model.
- The request reads that card. It does not fill a rate from `sampling.py`.
- A request sampling field replaces that field for the call.

- The file key `default` is the id harnesses and `favlo web` use when none is named.
- The first language registration writes `qwen38_27b:thinking`.
- A stored value stays until it is replaced.

`pipeline`, `runtime`, `directory`, `source`, and `pipeline_root` are the row's identity.

- `runtime` is `metal41`, `cuda`, or `portable`.
- `serve` opens `directory` and imports `qwen38_27b.portable`.
- A row that still says `metal41` loads that same entry when the listener was started with the portable entry rule.
- `metal41` re-exports that pipeline object so a listener that still imports the device name serves it. The device opens from `portable` `open_runtime`.
- `source` is the BF16 checkout quantize checks.
- `resident_percent` is stored as null and discarded at open.
- This pipeline does not read `parts`.

## Kernels

- `kernels` compiles this package's shader library and fails if any kernel in that library does not produce a pipeline.
- It then dispatches the 64×64 and 64×32 fp4 `matmul2d` tiles, the 32×128 fp4 and fp8 tiles, the fp8 64×64 weight tile, an fp4 and an fp8 restore into int8, the 64×64 and 32×128 int8 tiles, the int8 scale epilogue, the fp4 GEMV, the four-row fp4 GEMV, the four-row fp8 GEMV, the fused fp8 gate and up projection, the two-activation fp4 GEMV, multiplicative RMSNorm, SwiGLU, one Gated DeltaNet step, the 10240-channel convolution, an E4M3 decode, partial RoPE at position 0, a top-k sample, image position ids, a patch cast, a four-token causal fp8 attention, an fp8 embedding gather, a vision fp8 row restore, the tanh GELU, and the erf GELU.
- The host formulas for those dispatches live in `qwen38_27b/checks.py`.

- The DeltaNet state is float32, 48 heads of `128×128`.
- The step decays the state by \(\alpha\), writes \(\beta(v - Sk)k^\top\), and reads with the query.
- \(\alpha = \exp(-\exp(A_{\log})\mathrm{softplus}(a + \mathrm{dt\_bias}))\) and \(\beta = \mathrm{sigmoid}(b)\).

- Decode applies that step once per token.
- Prefill uses the same recurrence across the tokens of a chunk of at most 2048.
- Each head keeps its state row on the thread for that chunk and writes the row back once.
- Query and key are repeated three times across the 48 value heads.
- The mixed vector is 10240 wide (query at 0, key at 2048, value at 4096). The output gate is 6144 wide.
- The head RMSNorm multiplies by the stored gain, \(x / \mathrm{rms} \cdot w\). The gate is SiLU.
- `in_proj_a` and `in_proj_b` are stored with 64 rows so the matmul tile is full. The recurrence reads heads 0 through 47.
- This form is what `kernels` checks. A BF16 layer step has not accepted it.

## Record

- `quantize` streams a Hugging Face BF16 checkout into `~/.favlo/models/Qwen3.8-27B-fp4`.
- Language projections and the feed-forward are fp4 E2M1 with an E8M0 scale every 32 along K.
- The embedding, `lm_head`, and MTP matrices are fp8 E4M3 with an E8M0 scale every 32 along K.
- Vision-tower matrices are fp8 E4M3 with an E8M0 scale every 32 along K. Vision norms and biases stay Metal `half`.
- Rows are stored as a multiple of 64 and K as a multiple of 256.

- One-dimensional parameters stay Metal `half`: RMSNorm gains, `A_log`, `dt_bias`, and biases.
- The depthwise convolution stays `half` with shape `[10240, 4]`.
- `--ffn-fp8` is a percentage of the 64 language feed-forward layers. Omitting it, or passing an empty value, promotes none.
- `100` stores all 64 as fp8 E4M3 and writes `~/.favlo/models/Qwen3.8-27B-fp8`.
- A percentage in between writes `~/.favlo/models/Qwen3.8-27B-fp8-e<P>`, where `<P>` is that percentage. `20` writes `~/.favlo/models/Qwen3.8-27B-fp8-e20`.
- The layer count is the largest whole number that does not exceed that percentage, so `20` is 12 layers. Those layers are the highest BF16-to-fp4 relative errors. Gate, up, and down move together.
- `quantize` stores MTP matrices as fp8 E4M3 in `mtp.bin`. One-dimensional MTP parameters stay Metal `half` in that file.
- `calibrate` rewrites the language projections of a finished record. The embedding and `lm_head` stay round-to-nearest fp8. Vision-tower matrices and MTP stay the round-to-nearest fp8 pack.
- The codes are GPTQ with the FOEM column update at β = 0.1. The grid stays E2M1 with an E8M0 scale every 32. The lazy block is 128.
- Calibration reads the shared corpus in [../calibration/calibration.md](../calibration/calibration.md): 128 sequences of 2048 tokens, 34 SWE, 34 code, 34 tool, and 26 chat. This pipeline renders each row with its own chat template.
- Each pass prefills those sequences for eight layers. The input Gram is a half-precision `XᵀX` through one `matmul2d` per activation, accumulated in float32 on device. The inverse factor is a float32 Cholesky on that Gram, also on device, and the output-error score is a device quadratic form. The column update runs on device, and the next 4096-row block is staged while the current block is still running. BF16 rows are read from the checkout in sequential 8 MiB pieces, in shard order. The next pass sees the replaced codes. A pass that does not fit is retried one layer at a time.
- A matrix whose FOEM output error on that Gram is above the round-to-nearest error keeps the round-to-nearest codes.
- A finished calibrate writes `quantization` `gptq-foem` on the manifest and registers the folder.
- `mtp-half` rewrites MTP matrices in `mtp.bin` to Metal `half` and drops any MTP bytes still in `resident.bin`.
- A new `quantize` sets `layout` to 2.
- `resident.bin` is name-sorted text, then layers 0 through the last as gate, up, and down.
- MTP tensors are `mtp.bin`. Vision tensors are `vision.bin`. Offsets in each file start at 0 and sit back to back. A text open does not open either file.
- Those tensors sit back to back. The 128-byte gap between tensors is not written.
- Each tensor is still its data, then `scale_pad`, then its scales. `scale_offset` is that pad.
- A manifest with no `layout`, or a `layout` other than 2, keeps shard order and the 128-byte gap.
- The loader for `layout` 2 reads the wired prefix of `resident.bin` in 8 MiB pieces. Text and the wired layers are one read. `mtp.bin` is read only when MTP is on, into the same device image after the text block.
- Unwired layers stay out of that read.
- An unwired layer is one read of its gate, up, and down into the stage.
- A vision request reads `vision.bin` into a second buffer.
- An older manifest still seeks to each file offset and writes the span at its device offset.
- The registry row written by `quantize` or `models add` sets `mtp` true and `mtp_depth` 3 when that row does not already store `mtp`.
- The pack is a first rounding of the BF16 head, on the thesis that this raises the accept rate. That rate is not measured.
- A partial percentage writes `ffn_error.json` before packing.
- A finished directory has `manifest.json` with `complete: true`. Running quantize again on that directory returns it when the percentage matches. An unfinished directory resumes from `quantize_progress.json`. A progress file with `layout` 2 resumes the dense writer. Each finished tensor stores a SHA-256 of its bytes, and those bytes are on disk before the progress file names them. A tensor with no digest, or whose bytes do not match, is written again. A progress file without `layout` resumes the shard-order writer. A recorded digest that does not match truncates that file from the tensor's offset and writes the tail again.
- A matrix is on disk before `foem_progress.json` records its name. A name that is missing there is packed again.
- The format bound is [research/ffn-fp8-budget.md](research/ffn-fp8-budget.md).
- Prefill restores each feed-forward matrix from that packed fp4 or fp8 record into one int8 stage.
- Decode reads gate, up, and down with `gemv_fp4_x4` or `gemv_fp8_x4`.
- A decode step submits every 4 layers as its own command buffer.

`delete <folder-or-alias>` removes:

- that registry row
- the packed directory under `~/.favlo/models/`
- a checkout still under `~/.favlo/models/` when no other row uses it
- that record's prefix files under `~/.favlo/prefix/qwen38_27b/`

A checkout outside `~/.favlo/models/` stays. A `:instruct` or `:thinking` suffix deletes that same model.

`bf16` does not run a layer against the stored BF16 values.

## Forward

- `serve` and `complete` apply the prompt in chunks of at most 2048 tokens, then draw one token at a time.

- A chunk submits every 4 layers as its own command buffer while every feed-forward layer it runs is in the device buffer.
- A layer that stays in the record is copied into one stage before its matmul. The next copy waits until that command buffer has finished.
- Temperature 0 is the on-device argmax. A positive temperature draws on device.
- Presence and frequency subtract on device from a resident count of kept tokens. The kept id increments that count in the next sample's command buffer.
- A logit bias, including a closed think id, stays a short explicit list on that same buffer. The host reads the chosen id.
- The prefix flush and the stop check stay on the generate thread.

Console and timing:

- `serve` draws a load row while the wired tensors are read, then the cache and the scratch are copied, then a prefill row that counts tokens as each chunk finishes. `layout` 2 reads the wired prefix. An older manifest reads each span in file order.
- The decode row counts kept tokens and does not draw a bar.
- Each count posts onto `favlo.host_progress`. That host thread builds the fact for the console queue, and the CLI thread paints it.
- A row opens with `console.begin`, advances through `publish_count`, and closes with `format_rate`.
- Pretty holds the prefill and decode close lines until the request closes.
- The sample loop does not print a tok/s line. Prompt, cache, prefix, MTP, and context diagnostics go through `console.note`.
- The prefill clock starts at the uncached forward, after the prefix restore, and ends when the first output token is sampled. The forward that produced that token stays in prefill.
- The decode clock starts at that same sample and ends at the last sample.
- A token sent between samples stays in decode. The last send stays outside it.
- The prompt prefix write stays outside prefill.
- One output token leaves the decode duration at 0.
- The phase line and `usage.timings` use those seconds. `prompt_n` is the uncached prompt count and `predicted_n` is the completion count. A zero duration writes a rate of 0.

Streaming:

- A Responses stream emits `response.created`, `response.in_progress`, output-item and text deltas, and `response.completed`.
- The sample loop enqueues each token id. A separate thread decodes that id and writes the delta.
- The stream does not send `data: [DONE]`.
- `POST /v1/chat/completions` writes those events back as a `chat.completion.chunk` with `id`, `object`, `created`, and `model`, framed as HTTP chunked encoding, and ends with `data: [DONE]`.
- An empty delta is sent as each prefill chunk finishes, after the message item is open, and that item is closed before the response completes.
- Reasoning is `delta.reasoning_content` until `</think>`. The reply is `delta.content`.
- A tool call streams as `delta.tool_calls` with an `index`: the name when `<function=` closes, then argument pieces that concatenate to one JSON object.
- `tool_choice` `none` keeps the function list in the template, blocks tool-call tokens in the reply, and does not send `tool_calls`.
- After the first `</think>`, that close id is blocked from later draws so think markup stays out of the reply.
- The chunk before `data: [DONE]`, and a non-streaming completion, carry the same `usage`: `prompt_tokens`, `completion_tokens`, `total_tokens`, `context_length`, and `prompt_tokens_details.cached_tokens`. `context_length` is the served window, 131072.

Cancellation and prefill int8:

- A closed client, SIGINT, or SIGTERM stops the forward before the next chunk and before the next token. A chunk that has already been submitted runs to completion.
- Feed-forward gate, up, and down, and the Gated DeltaNet qkv, z, and out, are restored from the packed matrix into one int8 stage and multiplied as int8 × int8.
- One channel scale replaces the group of 32. The down projection uses a 32×128 tile.
- Gate and up store that scaled product as half. SwiGLU promotes those halves and stores half. The down projection reads that half. The residual add stays float.
- Attention projections, `in_proj_a`, and `in_proj_b` stay half × fp4 or half × fp8 tiles of 64 by 64.
- A language projection whose tile grid is at least 8 by 8 walks those tiles in Morton order. The fp8 down projection stays row-major.
- Decode does not read the stage.

Sampling on device:

- The argmax token is a four-row fp4 GEMV. The vocabulary reduction stays on device and writes one id. A tie keeps the lowest index.
- Top-k 20, the card value, is a grouped reduction.
- A wider top-k, or a draw with no top-k, scans the logits on device.
- The uniform is one value from the request generator. The inverse CDF walks the remaining tokens in id order.

- The position limit is the checkpoint's `max_position_embeddings` (262,144).
- The served window stops at 131,072.
- The byte totals for that window are [memory-usage.md](memory-usage.md).

Context length and fit:

- The live length starts at 2,048 and grows by 2,048 to cover the prompt and the next decoded token.
- `serve --max-memory` and `complete --max-memory` cap that ledger, as a byte count or a `GiB` or `MiB` size. Omitting the cap uses the ledger's full answer.
- The fit uses the larger answer seen so far.
- The fit claims the prefill workspace, the decode buffers, the DeltaNet state, and the convolution history first, then the key/value cache and the attention scratch at the length being fitted.
- Text tensors other than feed-forward images are claimed next: the Gated DeltaNet projections, the full-attention projections, the embedding, `lm_head`, and the half vectors.

Vision:

- Vision-tower matrices are fp8 E4M3. The tower multiplies them with `prefill_fp8_n64` and restores the position table with `dequant_fp8_rows`. An older record whose vision matrices are fp4 still uses `prefill_fp4_n64` and `dequant_fp4_rows`.
- Vision tensors stay in `vision.bin` until a message contains an image.
- That request reads the file into a second buffer.
- That request runs the tower's 27 blocks and replaces the image placeholder with one token per 2×2 patch block.
- The tower resizes a still so both sides are multiples of 32 and the pixel count stays inside the checkpoint processor, 65536 through 16777216.
- A chat image is an `image_url` part: an `http` or `https` URL, a `data:` URL, base64, or a stored `favlo://images` URI. PNG, JPEG, GIF, and WebP decode to RGB.
- `detail` `low` uses the 65536-pixel budget. `auto`, `high`, and `original` use the full range.
- `min_pixels` and `max_pixels` on that part replace the budget and must sit inside the same edges.
- The request logs `vision image` before those bytes are read, then the patch grid and the merged token count.
- Each still is one file under `~/.favlo/vision-cache/qwen38_27b/`, keyed by the checkpoint path, the SHA-256 of its bytes, and the pixel bounds.
- The file holds the merged rows `[tokens, 5120]`, the patch-grid height, and the patch-grid width.
- The process does not keep those rows. The current request uploads the rows it needs and releases that device copy when the request finishes.
- This pipeline accepts a still.
- A span whose tokens are inside the prefix hit logs `vision cached` and uploads no rows. A span past the hit reads that file.
- A miss runs the tower, logs `vision patches` and `vision merged`, and stores the rows.
- A hit logs `vision cache` and does not run the tower. A second copy of a still already in the prefix is that pair of lines.

Prefix, positions, and memory pressure:

- Before decode, the prefix file stops at the generation suffix, `<think>\n` when thinking is open and `<think>\n\n</think>\n\n` when it is closed.
- A later prompt that omits that suffix still hits through the still.
- Text keeps one position id on every RoPE axis. An image token keeps a constant temporal id and writes the merged row and column on the other two.
- Prefill writes each chunk of those ids on device. The tower casts the patch matrix on device before the first projection.
- Bytes left after that claim wire whole feed-forward layers, from layer 0 upward.
- A layer that does not fit is read from the record into one stage before that layer runs. The stage is the size of the largest unwired layer.
- When the prompt still does not fit, the MTP head leaves the device buffer: its projections, its feed-forward, its norms, its key/value plane, and the draft mix buffer. Prefill skips the MTP block, and decode already does not run it.
- Language feed-forward layers then leave from the last index downward. The cache is not shortened to bring a layer back.
- A growth copies the live cache to the host and reserves that copy in the budget before it chooses the next image.
- When the next image keeps the same weights, only the key/value planes are replaced and the weight buffer stays. The planes that were replaced are released once the new ones are installed.
- A new weight image releases the previous image the same way.
- When the reserved budget cannot cover the next token, the current image stays and decode stops at the live length.
- A growth between samples stays inside the decode clock. That growth notes `context` with the new length.
- When the MTP head is already gone and every language feed-forward layer is unwired, a further token stops at the live length.
- There is no expert atlas.
- A different folder or a different pipeline closes this runtime before the next one loads.
- `close` writes the live prefix, finishes an open command buffer, and marks the resident buffer, the key/value planes, and the scratch reusable before it returns those spans.
- Those bytes stay in the budget until the kernel reports them reclaimable. `close` also marks the weight file's cached pages reusable.


- The live key/value cache defaults to `half` on the 16 full-attention layers.
- The registry field is `kv_cache` with value `half` or `fp8_e4m3`.
- An omitted cache uses `half`.
- `f16` and `fp16` resolve to `half`.

`fp8_e4m3`:

- Stores Metal `metal_fp8_e4m3`.
- A key is `[head, token, channel]` with an E8M0 scale every 32 channels.
- A value is `[head, channel, token]` with an E8M0 scale every 32 tokens.
- Both the score product and the value mix are `matmul2d` (264 bytes per head per token; 33,792 across the language layers, 35,904 with MTP).
- Prefill pads the token count so the six queries of a key/value head fill a 64-row tile, scores 2048 keys at a time, and mixes values with the context length as the token stride.
- Decode pads the six queries to eight rows, drops the two padding rows, and mixes every 512-key block of a head in one dispatch.
- Softmax writes float32 weights on the score tile.
- Each fp8 value-mix window divides by that row's peak, multiplies in float16, and restores the peak.

`half`:

- Stores Metal halves with no scale plane, 512 bytes per head per token (65,536 bytes per token across the language layers, 69,632 with MTP).
- A key is `[head, token, channel]` and a value is `[head, channel, token]`.
- Prefill scores with `prefill_half_n64` and mixes values with `prefill_f16_n64_stride`.
- Decode scores with `prefill_f16_m8` and mixes every 512-key block with `kv_pv_f16_split8`.
- The same query pad, softmax, and peak restore as `fp8_e4m3` apply.

Recorded rates and prefix store:

- A vision coding-agent run on this cache, MTP off and store off, prefilled at 290.11 tok/s and decoded at 14.27 tok/s on the thinking card, and prefilled at 283.42 tok/s and decoded at 13.98 tok/s on the instruct card.
- A coding-agent run on this cache with the still omitted, MTP off and the thinking card, prefilled at 182.04 tok/s and decoded at 13.95 tok/s ([research/coding-agent-half.md](research/coding-agent-half.md)).
- A prefix file stored before values moved to the token axis used the tag `half` and is not loaded.
- `complete` takes `--kv-cache half` or `--kv-cache fp8_e4m3`.
- A prompt that extends the live tokens continues from the first new token.
- Any other prompt writes that sequence through the shared prefix store and loads the longest stored strict prefix of the new tokens.
- That load reads one stored plane, copies it into the cleared device plane, and drops the host bytes before it reads the next plane.
- The file holds the packed key and value positions, the DeltaNet state, and the convolution history.
- While the MTP head is resident the file also needs that plane, and a file without it is not installed.
- After the head has been dropped, the 16 language planes are enough.
- The weight record does not store that cache.
- An exact-length file is not sampled; the next token is still stepped.


- RMSNorm on the residual stream, the final norm, and the query and key is the zero-centered form, \(x / \mathrm{rms} \cdot (1 + w)\).
- The Gated DeltaNet head norm multiplies by \(w\).
- Full attention applies that norm to the query and the key over 256 channels, then partial RoPE on the first 64 channels with \(\theta = 10^{7}\).
- A text position is written on every mRoPE axis, so the rotation is plain RoPE.
- The scale is \(1/\sqrt{256}\).
- `q_proj` is 256 query channels and then 256 gate channels per head.
- The sigmoid of the gate multiplies the attention output before `o_proj`.
- The feed-forward is SwiGLU with intermediate width 17408.

- One decode step reads the fp4 language projections and the fp8 head.
- The embedding contributes one gathered row.
- Convolution and norms are Metal `half`.
- The isolated projection sum is a measurement in [research/kernel-ceilings.md](research/kernel-ceilings.md).

Measured forward rates on this pipeline. Each run is filed under the linked research note.

- A warm run of the uniform fp4 record, with the full 262,144-token cache allocated, measured 353.54 tok/s on a 2048-token prefill (5.79s) and 15.29 tok/s on 64 argmax tokens after a 58-token prompt (4.19s). [research/recorded-forward.md](research/recorded-forward.md)
- The 2048-token prefill repeated one token id. The decode prompt was the carrot question.
- A later run that read repository files until the prompt passed 65,536 tokens, and continued to 83,461, measured 230.07 tok/s prefill over 83,435 tokens (362.65s) and 13.18 tok/s decode over 39 tokens (2.96s). The last request started from a 45,789-token cache hit and prefilled the remaining 37,672 tokens at 193.43 tok/s.
- A run with the MTP plane resident and the serial argmax read repository files past 65,536 tokens and continued to 86,590. That run measured 200.38 tok/s prefill over 86,391 tokens (431.13s) and 9.03 tok/s decode over 327 tokens (36.21s). Its last request had a 46,548-token cache hit, prefilled 40,042 tokens at 177.88 tok/s (225.10s), and decoded 128 tokens at 8.42 tok/s (15.20s).
- A later argmax run, temperature 0, read repository files past 65,536 tokens and continued to 86,641. That run measured 197.39 tok/s prefill over 86,442 tokens (437.92s) and 9.65 tok/s decode over 327 tokens (33.87s). Its last request had a 46,599-token cache hit, prefilled 40,042 tokens at 175.25 tok/s (228.49s), and decoded 128 tokens at 9.85 tok/s (12.99s).
- A later warm run of `Qwen3.8-27B-fp8-e20` (12 feed-forward layers at fp8), with the cache at 131,072 positions, measured 330.28 tok/s on a 2048-token prefill (6.20s) and 15.30 tok/s on 64 argmax tokens after the carrot prompt (4.18s).
- A warm run of that mixed record with the int8 prefill stage, the cache at 4,096 positions, the MTP head resident, and all 64 language feed-forward layers wired, measured 512.61 tok/s on a 2048-token prefill (4.00s) and 15.66 tok/s on 64 argmax tokens after the carrot prompt (4.09s). [research/int8-prefill.md](research/int8-prefill.md)
- A file-agent run of that mixed record started at 2048 positions, grew to 47104 and then 92160, and kept the MTP head and all 64 language feed-forward layers resident. It measured 179.56 tok/s prefill over 91802 tokens (511.27s) and 11.80 tok/s decode over 142 tokens (12.03s). The coding agent on the same record measured 299.54 tok/s prefill over 653 tokens (2.18s) and 14.73 tok/s decode over 309 tokens (20.98s).
- A later run of the same two commands measured 189.11 tok/s prefill over 101579 tokens (537.13s) and 10.99 tok/s decode over 3093 tokens (281.41s), and the coding agent measured 329.34 tok/s prefill over 853 tokens (2.59s) and 14.78 tok/s decode over 479 tokens (32.40s). [research/mixed-agent-forward.md](research/mixed-agent-forward.md)
- The page needle on the `half` and `fp8_e4m3` key/value planes, with MTP on, at 65536 and 131072 tokens, and on `fp8_e4m3` with MTP off at 65536 tokens, is a measurement in [research/needle-page.md](research/needle-page.md).
- The retrieve needle on `fp8_e4m3` with MTP off, at 65536 tokens and depths 0 and 0.5, is a measurement in [research/needle-retrieve.md](research/needle-retrieve.md).
- The coding agent on that plane with MTP off, both thinking cards, with and without the horse still, is a measurement in [research/coding-agent.md](research/coding-agent.md).
- The same agent on `half` keys and values, MTP off, with the horse still, is a measurement in [research/coding-agent-half.md](research/coding-agent-half.md).
- The cold synthetic instruct prompts at 512 and 10000 tokens are a measurement in [research/synthetic-prompt.md](research/synthetic-prompt.md).
- The same lengths with MTP on at depth 3 are a measurement in [research/synthetic-prompt-mtp.md](research/synthetic-prompt-mtp.md).
- The synthetic prompt on `half` keys and values, at 512, 1024, 4096, and 10000 tokens, is a measurement in [research/synthetic-prompt-half.md](research/synthetic-prompt-half.md).
- The same lengths on the full-fp4 GPTQ-FOEM record, with `half` keys and values and MTP off, are a measurement in [research/synthetic-prompt-fp4.md](research/synthetic-prompt-fp4.md).
- On 30 October 2026 the coding agent with MTP on at depth 3 measured 308.17 tok/s prefill over 2752 tokens (8.93 s) and 15.39 tok/s decode over 823 tokens (53.46 s), context 3265 over 8 requests.
- On 1 November 2026 the same command with MTP off measured 302.30 tok/s prefill over 2763 tokens (9.14 s) and 14.36 tok/s decode over 942 tokens (65.60 s), context 3359 over 8 requests.
- With MTP on at depth 3 it measured 298.38 tok/s prefill over 2766 tokens (9.27 s) and 15.34 tok/s decode over 997 tokens (64.98 s), context 3432 over 8 requests.


- The MTP block is one full-attention layer.
- At each position it reads the backbone residual after the final language norm, and the embedding of the next token.
- Each vector is RMSNormed again.
- The embedding half is concatenated in front of the residual half, which is the order that matches this checkpoint; equation (21) of the DeepSeek-V3 report writes the residual half first.
- `mtp.fc` projects that 10,240-wide vector back to 5,120.
- A later draft reads the previous draft's `mtp.norm` output in place of the language residual.

Decode and draft:

- Decode multiplies MTP query, key, and value with `gemv_fp8_x4`. Prefill uses the fp8 64-row tile.
- Language layers stay on the fp4 `attn_qkv` kernel.
- `mtp.norm` plus the shared `lm_head` argmax is the draft. Prefill fills that plane while the head is resident.
- A chat request drafts with it when `mtp` is true and the head is resident.
- A request that omits `mtp` uses the registry row. A row that omits `mtp` does not draft.
- The opening reads `mtp.bin` and its key/value plane only when that resolved flag is true. A false flag does not open the file.
- Temperature, penalties, thinking, and the sampling card do not change that flag.
- The draft length is `mtp_depth`. A request that omits it uses the row. A row that omits `mtp_depth` drafts three tokens.
- One window drafts in one command buffer. The next draft reads the previous id from device. The host reads those ids once when the chain ends.

Span verify:

- Three feeds share one read of each fp4 down, out, Gated DeltaNet, and attention weight through `gemv_fp4_span3`, `gdn_in_proj_span3`, and `attn_qkv_span3`.
- Gate and up of the first two feeds are `ffn_gate_up_span2`. The third feed reads gate and up again with `ffn_gate_up`. Two feeds use the span2 forms.
- Each attention mix is the serial decode path, one token at a time.
- After the window, one command buffer scores every residual through ``lm_head`` and argmax. A feed past the third is one serial step.
- Twelve language feed-forward layers are fp8. A three-token window multiplies each gate and up with `span_fp8_m8`, an 8-row `matmul2d`. Five rows are zero. The first three rows are the activations. The down projection stays on `gemv_fp8_x4`, once per token. A two-token window stays on `gemv_fp8_x4`.
- Temperature 0 keeps a draft while it matches the target argmax.
- A positive temperature, a penalty, or a logit bias samples that row and keeps the draft while the sample matches.
- The DeltaNet state and the convolution history are copied into device snap buffers at the start of the span command buffer.
- Each linear layer records its pre-convolution rows.
- A rejected tail restores that snap and replays those rows through the convolution and the recurrence. The language weights are not read again.
- `mtp` false stays on the serial sampler. The decode status line is `mtp` accepts over tries. A full accept keeps the span state.
- The earlier paired projection run is [research/span-draft.md](research/span-draft.md).
- A full-accept window of that verify, on an M5 Pro with 48 GB, summed to 137.9 ms, 21.75 tok/s when MTP matrices were still fp8. With Metal `half` MTP the bandwidth ceiling is 128.5 ms, 23.4 tok/s. [research/mtp-window.md](research/mtp-window.md)
- Vision weights are packed when the checkout has them. A text request does not run the tower.


`reasoning.effort` selects thinking. The official template accepts `low`, `medium`, and `xhigh` (its default) when thinking is on. Every listed OpenAI effort is accepted.

- `resolve_effort` in `sampling.py` maps an unsupported name to the next higher supported value, and when none is higher, to the next lower (`minimal` becomes `low`; `high` and `max` become `xhigh`).
- `none` closes thinking. Any other resolved name opens it and is passed to the template.
- An omitted effort uses the row's `reasoning_effort` when it stores one, then `enable_thinking`, else the pipeline default.
- The variant suffix does not open or close thinking and does not change the sampling card.

Request fields:

- The Responses body has no `enable_thinking` field and no `preserve_thinking` field.
- A Chat Completions body may set `preserve_thinking` or `chat_template_kwargs.preserve_thinking`; that flag is copied onto the generation path.
- Omitted `preserve_thinking` is off.
- A request value wins over the registry row.
- A string is rejected.
- With the flag off, the prefix stops at the latest user message and that file is pinned.
- A prompt that already ends on the user message pins the tokens before the generation suffix instead.
- With the flag on, historical think blocks stay.
- A user message after a user or tool message inserts an empty assistant turn so the next prompt remains a prefix.
- A required tool call is encoded with thinking closed.
- A later thinking turn repeats that same closed block before the call.
- A `<tool_call>` drawn while the think block is still open is stored after the template close (`</think>\n\n` when no reasoning tokens were drawn, `\n</think>\n\n` when they were) and sampled again.
- `favlo:prefix_budget` and `favlo:prefix_scratch` select that run's prefix partition.
- `favlo:mtp` and `favlo:mtp_depth` override the registry row.
- Omitted, the row applies.
- `favlo:fill_decode` true keeps sampling through stop ids and a repeated tail until the output cap.
- `max_output_tokens` counts the completion.
- A value below 16 is rejected.
- Hitting the cap sets status `incomplete` and `incomplete_details.reason` `max_output_tokens`.
- `store` defaults to true.
- The listener's response chain keeps that response.
- A later request can send `previous_response_id`.
- The chain rebuilds one transcript, including a reasoning item, and drops messages the client sends again, before the pipeline encodes.
- The pipeline does not read `store` or `previous_response_id`.
- `store` false drops the response and puts the trace in `encrypted_content`.
- `truncation` `auto` drops the oldest input items until the prompt fits the served window, keeping a leading system message.
- Any other value rejects an input that does not fit.

Chat template and sampling:

- The chat template is the checkout's `chat_template.jinja`.
- The tokenizer and the compiled template are kept for the process, and a request renders the template it already compiled.
- An assistant turn with no reasoning renders `<think>\n</think>\n\n` while thinking is on, the same bytes as a generation that closes thinking immediately, so the next turn keeps the stored tokens.
- The checkout template writes a blank line in that block. Render keeps the blank line only when thinking is off.
- Thinking stays open unless the request sets `enable_thinking` false.
- Preserved thinking stays off unless the request sets `preserve_thinking` true.
- `chat_template_kwargs.preserve_thinking` is that same field, and a top-level value wins when both are set.
- False keeps a think block only on assistant turns after the latest user message. True keeps one on every assistant turn.
- A request that omits effort leaves the template default, xhigh, when thinking is open.
- The Responses body sets temperature and top-p. Top-k and the presence penalty come from the sampling card. Frequency stays 0.
- That body has no seed and no logit bias, and a chat request does not copy those fields onto it.
- An omitted `max_tokens` does not cap the completion. It stops on a stop id or at the last context position.
- The served window stops at 131072 tokens. `settings.json` key `max_tokens` is that cap when the request omits it.
- Temperature 0 is an argmax of the adjusted logits.
- A positive temperature keeps the top-k scores, then the nucleus (Holtzman et al.).
- A draw is discarded when encoding the decoded completion would not yield that same token, and another token is drawn. The stored prefix then stays a prefix of the next prompt.
- Presence subtracts once from each completion token already drawn. Frequency subtracts once for every earlier copy of that token. Both follow the OpenAI logit update.
- A span of 16 to 64 tokens that copies the span before it ends the completion.
- Stop ids are 248046 and 248044. The Responses body has no stop list. A chat `stop` value is accepted and does not cut the completion.
- A `tool_choice` that names one function turns thinking off, so the call is not left inside an open think block.
- A function with parameters forces `<tool_call><function=name>` as the start of the completion.
- A function with no parameters forces that call closed and does not continue past it.
- The reply parser turns a finished call into an OpenAI `tool_calls` message.
- `tool_choice` `none` keeps the function list in the template, blocks tool-call tokens in the reply, and emits no function call.


Harness scores for this pipeline are in [benchmarks.md](benchmarks.md).

- `complete` writes one argmax carrot completion to `carrots.json` in the record directory.
- `tests/test_qwen38_27b_smoke.py` runs that prompt on this pipeline.
- The reply collects 6 carrots.
- Instruct and thinking share the selected sampling card.
- Thinking follows the resolved `reasoning.effort` or the row's `reasoning_effort` / `enable_thinking`.
- Thinking runs when the checkpoint template opens a think block, at the template default and at each reasoning effort that template names.
- `models` reads the shared registry.
- Registration copies the thinking and instruct rows from `sampling.py` as sampling presets, and stores `enable_thinking` plus `reasoning_effort` `xhigh`.
- A request that omits the variant uses the thinking row.

