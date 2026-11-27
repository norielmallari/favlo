# Z-Image — architecture

As-built detail for the `z_image_base` package. [README.md](README.md) is the summary.

Text-to-image for [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image).

- `favlo --z_image_base` loads `z_image_base.portable`. That package is the serve entry. `metal41` is the Metal device it opens.
- The DiT, the Qwen3 caption encoder, the VAE decoder, and the shaders live in `pipelines/z_image/metal41/z_image/`.
- This pipeline chooses the step count, the shift, and the classifier-free guidance.

The scheduler file sets shift 6. A request may set another positive shift and from 1 to 100 steps. When the request omits a sampler field, the registry row supplies `steps`, `guidance`, `shift`, `cfg_truncation`, and `cfg_normalization`. A row without a key uses 28, 4, 6, 1, and 0.

- Zero guidance runs one positive velocity.
- A positive guidance encodes the prompt and the negative caption, then mixes `v_prompt + guidance * (v_prompt − v_negative)`.
- `cfg_truncation` defaults to 1, which keeps the negative velocity on every knot.
- A value above 1 does the same.
- A value at or below 1 skips the negative call once `1 − sigma` exceeds it.
- `cfg_normalization` defaults to 0, which leaves the mix unchanged.
- A positive value rescales the mix so its L2 norm does not exceed that multiple of the positive velocity's norm.
- `true` means 1.

The packed record defaults to symmetric int8, one float32 scale per output row, the same plane as the served Turbo record. `--fp4` writes the E2M1 pack instead.

- Rank-1 weights and the pad tokens stay float16.
- The activation is quantized in groups of 128 along K.
- The int8 product applies those group scales and the output scale.

Those weights are under the Apache License, Version 2.0.

On an M5 Pro with 48 GB a printed 512 generation was 70.47 s and a printed 1024 generation was 362.05 s ([research/generation-time.md](research/generation-time.md)).

- `handle_image` returns `data[].id`.
- The PNG stays on disk.
- The listener pack adds `mediaUri`.

Download, pack, and drawing a picture are in [README.md](README.md).

- `setup` downloads the repository into `~/.favlo/models/Z-Image` from the Hugging Face resolve URL.
- `quantize` packs `~/.favlo/models/Z-Image-int8`, registers that folder, and stores that directory on the row.
- That is the served record.
- A new row also receives the sampler defaults.
- A key already on the row is left as written.
- `--fp4` packs `~/.favlo/models/Z-Image-fp4`.
- `--weights` is one `.safetensors` file or a directory of shards; with no flag, quantize uses the setup checkout.
- With no `--name` and no `--out`, that file or directory is packed to `~/.favlo/models/<name>-int8`, or `~/.favlo/models/<name>-fp4` when `--fp4` is set.
- `--name` is the folder under `~/.favlo/models/` and the registry id.
- `quantize` copies `tokenizer/` into the packed record, and generation reads that copy.
- A weights-only path copies the tokenizer from `~/.favlo/models/Z-Image` when that checkout is present.
- Otherwise pass `--tokenizer-source`.
- `kernels` compiles the shared shaders and checks the guidance mix against the host formula.

```text
uv run favlo --z_image_base setup
uv run favlo --z_image_base quantize
uv run favlo --z_image_base quantize --fp4
uv run favlo --z_image_base quantize --weights ~/.favlo/models/example-model.safetensors
uv run favlo --z_image_base quantize --weights ~/.favlo/models/example-model.safetensors --name example-model
uv run favlo --z_image_base kernels
```

- The default image is 1024×1024.
- Width and height are multiples of 16 and at most 2560.
- The aspect ratio is between 1:3 and 3:1.
- `--steps` may be from 1 to 100.
- The seed selects the initial noise.
- A picture is `favlo media`. The pipeline command does not draw.

The image agent reads [smoke.json](smoke.json): the prompt, the negative prompt, 512×512, and seed 0. Quality stays at the pipeline default.

The sampler fields that a request omits come from the registry row: `steps`, `guidance`, `shift`, `cfg_truncation`, and `cfg_normalization`.

## Registry

The row key in `~/.favlo/models/registry.json` is the packed folder, `Z-Image-int8` or `Z-Image-fp4`. Registration leaves `alias` null, so that folder is the public id. A sampler field is read from the file on each request. `directory` is copied at open, so close the resident model after changing it. The listener stays up.

```python
from favlo.registry import load_registry, save_registry

data = load_registry()
row = data["models"]["Z-Image-int8"]
row["steps"] = 28
row["guidance"] = 4
row["shift"] = 6
row["cfg_truncation"] = 1
row["cfg_normalization"] = 0
save_registry(data)
```

```text
uv run python -c 'from favlo.smoke_lock import unload_model; unload_model()'
```

| Field | When | Values |
|---|---|---|
| `steps` | request | An integer from 1 to 100. A missing key is 28. A request `steps` wins. |
| `guidance` | request | A number from 0 to 100. A missing key is 4. |
| `shift` | request | A number greater than 0 and at most 100. A missing key is 6. |
| `cfg_truncation` | request | A number from 0 to 100. A missing key is 1. |
| `cfg_normalization` | request | A number from 0 to 100, or `true` (1) or `false` (0). A missing key is 0. |
| `alias` | resolve | One name, with no colon and no slash, or `null`. |
| `pipeline_default` | omitted model | `true` on one row of this pipeline. Enabling it clears the mark on the other rows of this pipeline. |
| `directory` | open | The packed record `serve` opens. |

The file key `media.image` is the folder `favlo media` uses when the command omits `--model` and that folder is this pipeline. When the key is empty, image registration fills it. A stored key stays.

- The sampling card (`generate`, temperature 0) is copied at registration. This pipeline does not read it.
- `kv_cache`, `resident_percent`, `mtp`, `mtp_depth`, `enable_thinking`, `reasoning_effort`, `context_length`, and `max_prompt_tokens` may sit on the row.
- This open discards `kv_cache` and `resident_percent` and does not read the others.
- `context_length` is 1536 at registration.
- `pipeline`, `runtime`, `source`, and `pipeline_root` are the row's identity.

## Listener

- `favlo serve` must already be listening.
- `favlo media` does not start it.
- It exits when that port is closed.
- The command posts the body to the listener.
- Stdout is one `file://` URI.
- `--out` writes the pack JSON, `metadata` and `mediaUri`, and does not copy the PNG.
- `--model` is optional.
- An omitted `--model` uses the image default in the registry when that folder is this pipeline.
- Otherwise it uses the earliest folder registered for this pipeline.
- `--kind` is unnecessary. This pipeline serves one kind.

```text
uv run favlo media --pipeline z_image_base prompt="a red cube on a white surface" size=1024x1024 seed=0
uv run favlo media --pipeline z_image_base --model Z-Image-int8 --out pack.json prompt="a red cube on a white surface" negative_prompt="clutter" guidance=4 shift=6
```

`prompt` is required. `negative_prompt` is the unconditional caption. An empty value skips that text. `size` is `auto` or `WIDTHxHEIGHT`. `quality` is `auto`, `low`, `medium`, `high`, `xhigh`, `max`, `standard`, or `hd`. `seed` is an integer. An omitted `steps`, `guidance`, `shift`, `cfg_truncation`, or `cfg_normalization` uses that key on the registry row. A row without the key uses 28, 4, 6, 1, or 0. `cfg_normalization` also accepts `true` and `false`. The other fields are the ones `handle_image` accepts.

`handle_image` is a `MediaPipeline`. `favlo serve` publishes `z_image_base__generate_image` on `POST /mcp`. The arguments follow the OpenAI image generation request, plus `negative_prompt`, `steps`, `guidance`, `shift`, `cfg_truncation`, and `cfg_normalization`. A path under `/v1/images` is 404.

- `prompt` is required.
- `model` selects the row.
- A request draws one image.
- `size` is `auto` or `WIDTHxHEIGHT`, and `auto` is 1024×1024.
- An omitted `generate_image` size is that same frame.
- Each edge is a multiple of 16, from 16 to 2560.
- The aspect ratio is between 1:3 and 3:1.
- `quality` accepts `auto`, `low`, `medium`, `high`, `xhigh`, `max`, `standard`, and `hd`.
- Every accepted value runs the same sampler.
- The response reports `low`, `medium`, `high`, `xhigh`, or `max`.
- `auto`, `standard`, and `hd` are reported as `high`.
- That reported value selects the PNG zlib level: `low` is 9, `medium` is 7, `high` is 5, `xhigh` is 3, and `max` is 1.
- A lower quality uses higher compression.
- The samples stay the uint8 decode.
- `background` accepts `auto` and `opaque`. Both leave an opaque RGB PNG.
- `transparent` is refused.
- `moderation` accepts `low` and `auto`.
- `style`, `user`, and `safety_identifier` are accepted.
- A non-empty `safety_identifier` is echoed.
- Otherwise a non-empty `user` is echoed.
- `output_format` must be `png`.
- `response_format` must be omitted or `b64_json`.
- `stream` must be omitted or false.
- `partial_images` must be omitted or 0.
- An omitted `seed` is a random integer.
- A provided integer selects the image.
- `steps` is an integer from 1 to 100.
- `guidance`, `shift`, `cfg_truncation`, and `cfg_normalization` are numbers.
- `cfg_normalization` also accepts `true` and `false`.
- An omitted sampler field uses the registry row for that model.

The seed, the prompt, the negative prompt, `startdatetime`, `enddatetime`, and the other parameters are written under `generation` in `~/.favlo/images/<id>.png.json` (the shared media metadata schema). Both times are UTC. The start is when the job opened. The end is when the PNG was stored.

- The uint8 decode is written to `~/.favlo/images/<id>.rgb`.
- The PNG is encoded from that file and written to `<id>.png` before the response is built.
- The handler returns `data[].id`, the file stem.
- The reply has no PNG bytes.

`resources/read` of `favlo://images/{id}.png` returns the PNG and that metadata JSON when present. It does not take the request lock. Both files stay until `image_ttl_seconds` in `~/.favlo/settings.json`. The default is five days. A sweep when the listener starts, and again after each image is stored, moves a pair that has reached that age to Trash.

The response is `created`, `background`, `data[].id`, `output_format`, `quality`, `size`, `safety_identifier` when one was sent, and `generation_seconds`. `generation_seconds` is `total`, `caption`, `vae`, and `steps`.

Opening the runtime reads the packed record under a `load` row counted in bytes. Each image opens a `sample` row counted in finished layers: the caption layers and the caption projection for each caption that runs, then each Euler step's two noise refiners, two context refiners, 30 main layers, and the final readout, with a second walk on a guided step, then 25 decoder pieces.

- The size is logged once when that row opens.
- The row names `caption`, `step i/n`, or `decode`.
- Each step line is logged as the velocity returns.
- The summary line is `generate`, then the caption seconds and the decoder seconds.
- The row closes as `sample done/total layers`.
- A pause closes that row as `sample paused` or `sample cancelled`.
- The next call opens a new row for the caption it runs again, the steps still left, and the decoder.

Edits and variations are not served. A chat completion on this row is rejected. The message still names `POST /v1/images/generations`.

A running image returns at a stage boundary when `cancel` or `preempt` is set. Cancel is checked before preempt.

- Cancel is read on the return from the caption encoder, each Euler step, and the VAE decode.
- Preempt is read on the return from each Euler step and the VAE decode.
- A chat that arrives while the record loads or the caption runs waits until that step returns.
- The latent from the step stays on the hold.
- The Metal dispatch already submitted finishes before that return.
- Cancel leaves `status` `in_progress`, keeps the same `id`, writes no further file, and drops the checkpoint.
- Preempt keeps finished host outputs on `image_hold` and returns the same `status` and `id`.
- The caption embedding stays on the device, so a resume runs the caption again.
- A finished Euler step keeps its latent.
- The resume uploads that latent and continues at the next step.
- A finished decode keeps the uint8 image.
- The resume encodes the PNG from those samples.
- Stored PNGs stay in `data` and are not drawn again.
- The finished response has no `status`.
- While the job is in progress, `stage` is `caption`, `step`, `decode`, or `store`.
- `progress` counts finished steps, decodes, and stored images and stays below 100.
- `eta` is the remaining Euler steps times the mean finished step.

Device spans come from the process memory manager.

- `MediaPipeline` calls `ensure_open` before the draw and always calls `close` when the request returns, including a pause or a failure.
- `ensure_open` runs the shared open gate (`wait_released`, then `room()` vs weights plus scratch for the named size) and reloads the record when closed.
- A larger ledger grows scratch up to the 2560 square.
- Scratch that already covers the image stays when a later answer is smaller.
- `--max-memory` caps that ledger through `memory.set_max_memory`.
- This package does not keep a second cap.
- `open_runtime` stamps the owner with the shared helper.
- `close` finishes the command buffer, sweeps that owner, and waits through the shared close gate until those pages are reclaimable.
- Caption encoding, each Euler step, and the VAE decode release the temporary spans from that stage when it returns.

`python -m harness.image --pipeline z_image_base --tool generate_image --model Z-Image-int8` calls that published tool on a serve that is already listening and reads the PNG. It does not score the picture. `python -m harness.image_smoke_agent --pipeline z_image_base --tool generate_image --model Z-Image-int8` is the vision check. It generates one picture at the pipeline default.
