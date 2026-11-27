# Download and register a model

A packed record is registered in `~/.favlo/models/registry.json`. `favlo serve` lists those rows. It does not scan `~/.favlo/models/` for a directory that was never registered.

16 GB of memory is required. 8 GB is not enough to run a model capable of real-world agentic workflows.

## Qwen3.5-4B

The official checkpoint is `Qwen/Qwen3.5-4B`. The steps are [qwen35_4b/README.md](../qwen35_4b/README.md).

On a terminal, `favlo serve` with an empty registry downloads that checkpoint, packs `~/.favlo/models/Qwen3.5-4B-fp8`, registers the alias `qwen35_4b`, and removes the BF16 checkout. The next `serve` continues from the files already written.

The same download and pack, without opening the socket:

```bash
favlo --qwen35_4b setup
```

`--keep-bf16` leaves the checkout. `quantize --src` packs a checkout that is already on disk.

## Qwen3.6-35B-A3B

The official checkpoint is `Qwen/Qwen3.6-35B-A3B`. The steps are [qwen36_35b_a3b/README.md](../qwen36_35b_a3b/README.md).

`favlo --qwen36_35b_a3b setup` downloads that checkpoint and packs it, without opening the socket:

```bash
favlo --qwen36_35b_a3b setup
```

`setup --repo example-org/example-model` downloads another repository that uses the same tensor names. `--repo` also accepts a `https://huggingface.co/org/name` link. With no `--name`, the folder and the registry id are the model name plus the quant format, `~/.favlo/models/example-model-fp8-e20` by default. `--name example-model` uses that folder instead. `--expert-fp8` is a percentage from 0 to 100. The default is 20 (`-fp8-e20`). `0` appends `-fp4`. `100` appends `-fp8-e100`. The official alias stays `qwen36_35b_a3b` on the default official pack. `--keep-bf16` leaves the checkout. `delete <folder-or-alias>` removes that row, the packed directory, and a checkout still under `~/.favlo/models/`.

`favlo --qwen36_35b_a3b quantize` does not download. It reads `~/.favlo/models/Qwen3.6-35B-A3B-bf16`, or the checkout named by `--src`. `--expert-fp8` is a percentage from 0 to 100. The default is 20, which writes `~/.favlo/models/Qwen3.6-35B-A3B-fp8-e20`. 0 writes `~/.favlo/models/Qwen3.6-35B-A3B-fp4`.

## Qwen3.8-27B

The official checkpoint is `Qwen/Qwen3.8-27B`. The steps are [qwen38_27b/README.md](../qwen38_27b/README.md).

`favlo --qwen38_27b download` fetches that checkpoint into `~/.favlo/models/Qwen3.8-27B-bf16` with plain HTTP. `--check` reports whether the volume has room and does not write the files. A short file is continued on the next run.

`favlo --qwen38_27b quantize` does not download. With no `--src`, it reads the Hugging Face cache snapshot for that repository. A missing cache is an error. `--src` names a local BF16 checkout, including `~/.favlo/models/Qwen3.8-27B-bf16`. A uniform pack is `~/.favlo/models/Qwen3.8-27B-fp4`. `--ffn-fp8 100` writes `~/.favlo/models/Qwen3.8-27B-fp8`. Any other percentage writes `~/.favlo/models/Qwen3.8-27B-fp8-e<P>`, where `<P>` is that percentage. `20` writes `~/.favlo/models/Qwen3.8-27B-fp8-e20`. MTP matrices in that pack are Metal `half`. The record is registered under the alias `qwen38_27b`, with `mtp` true and draft depth 3 when the row does not already store `mtp`. `delete <folder-or-alias>` removes that row, the packed directory, and a checkout still under `~/.favlo/models/`.

`download_suggestions` stores whether download reminders are enabled. Packing the record stays `quantize`.

## Z-Image-Turbo

The official checkpoint is `Tongyi-MAI/Z-Image-Turbo`. The steps are [z_image_turbo/README.md](../z_image_turbo/README.md).

`favlo --z_image_turbo setup` downloads that repository into `~/.favlo/models/Z-Image-Turbo`. `quantize --int8` packs `~/.favlo/models/Z-Image-Turbo-int8` and copies `tokenizer/` into that record. That is the served record. Generation reads the copy. `quantize` without `--int8` packs `~/.favlo/models/Z-Image-Turbo-fp4`. A later `quantize` on a finished record packs any missing VAE encoder tensors and leaves the other planes in place. `--weights` is one `.safetensors` file or a directory of shards. With no `--name`, the folder is that file or directory name plus `-int8` when `--int8` is set, or `-fp4` otherwise. `--name` is the registry id. `favlo media` accepts an optional source PNG and `strength`. The field detail is on the turbo note.

## Wan 2.2 TI2V-5B

The official checkpoint is `Wan-AI/Wan2.2-TI2V-5B`. The text encoder is `google/umt5-xxl`. The steps are [wan22_ti2v_5b/README.md](../wan22_ti2v_5b/README.md).

`favlo --wan22_ti2v_5b umt5 setup` and `umt5 quantize` write `~/.favlo/models/google/umt5-xxl-int8` with the tokenizer inside that pack. The steps are [umt5_xxl/README.md](../umt5_xxl/README.md). `setup` downloads the VAE. `quantize --weights` packs `~/.favlo/models/Wan2.2-TI2V-5B-int8`. That folder is the served record. A clip encodes with the umT5 directory on `parts.umt5`.

## ACE-Step

The official checkpoint is `ACE-Step/acestep-v15-xl-turbo`. `setup` downloads the Diffusers split `ACE-Step/acestep-v15-xl-turbo-diffusers`. The steps are [ace_step_15_turbo/README.md](../ace_step_15_turbo/README.md).

`favlo --ace_step_15_turbo setup` writes `~/.favlo/models/acestep-v15-xl-turbo`. That checkout holds the text encoder, the tokenizer, the condition encoder, the transformer, and the VAE. `quantize` packs `~/.favlo/models/acestep-v15-xl-turbo-fp8-fp4` and stores that directory on the row. `delete <folder>` removes that row and the packed directory.

## Default chat model

`~/.favlo/models/registry.json` may set top-level `"default"` to a variant id such as `qwen36_35b_a3b:instruct`. The first registered language model writes that field to its instruct variant when it is still unset. Agent harnesses and Favlo web read it when no model is chosen.

The same file may set `"embeddings"` to one embeddings folder id. The first registered row whose pipeline defines `handle_embed` fills an empty key. A later read fills a key that is still empty and saves it. `POST /v1/embeddings` uses that folder when the body omits `model`.

A model row may set `"pipeline_default"` to true. A call that names that pipeline and omits the folder opens that row. One pipeline keeps one such row; registry order wins if several are marked. When none is marked, the first registered folder for that pipeline is used. The kind default under `"media"` is a different field. It names the folder for a kind when the caller does not name a pipeline.

## Register a finished record

`models` lists the registry. Each line names the folder, the pipeline, the alias, the key/value mode, and whether MTP is on with its draft depth. A row that omits `mtp` is off. A row that omits `mtp_depth` uses 3. `set_model_mtp` on the configuration tools stores those two fields. A chat request that sets `mtp` or `mtp_depth` overrides the row. `models add` registers a directory under `~/.favlo/models/` whose manifest is already complete. `models alias` renames the alias of a folder. The same subcommands exist for each pipeline flag:

```bash
favlo --qwen36_35b_a3b models
favlo --qwen36_35b_a3b models add <folder> --alias <name>
favlo --qwen36_35b_a3b models alias <folder> <name>
favlo --qwen38_27b models
```

What the running server can see:

```bash
curl http://127.0.0.1:8129/v1/models
```
