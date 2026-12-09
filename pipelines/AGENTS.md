# Pipelines

## General

One package is one write set. Leave every other package's files untouched. The official list of packages is the root README. This file does not name one.

The README under `docs/` whose folder name matches that package is a summary. The as-built detail is `ARCHITECTURE.md` in that same folder. A process change updates the root `ARCHITECTURE.md`.

### Layout

A package name is an identifier. Layout is `pipelines/<model>/<runtime>/`. Import it as `{model}.{runtime}`. The model id, the directory name, and the CLI flag stem are the same underscore token. Runtimes are `metal41`, `cuda`, and `portable`.

Re-export `main` and `PIPELINE` from the package `__init__.py`. Use a regular package. A shader is a text file the module reads. Do not load a hyphenated entry file by path.

One module, one responsibility. Line count is not the trigger. Imports point one way: `formats` to `convert` or `session`, then `runtime`, then `commands`. When two modules need each other, move the shared names into a third module or leave the pieces together. Keep one class in one file. Do not split a class into mixins. Move a large source string, such as a Metal shader, into a text file the module reads. A namespace package is for one name split across distributions. A new model does not edit another package. Do not edit `src/favlo/cli.py` to register a runtime. Update that package's `ARCHITECTURE.md` in the same change that moves one of its modules. Update the README when the summary changes.

`favlo serve` is the inference entry. `GET /v1/models` lists the registry. The `model` field on `POST /v1/responses` loads that row. `POST /v1/chat/completions` translates into that request and translates the Response back. Quantize and the other non-serve commands use `favlo --<model>`.

The write set for one backend is `pipelines/<model>/<runtime>/`, `docs/<model>/`, and tests that import only that package. `PIPELINE` in the package is the model id. Registration loads `sampling.py` from the package that owns the row. Do not pass a sampling card into the registry.

All four extend `Pipeline`. Those classes do not run a forward, name stages, or branch on the pipeline. A kernel does not branch on the pipeline. A new abstract method on `Pipeline` updates every subclass of every seam. A new abstract method on one seam updates every subclass of that seam. A seam migration may edit every served subclass of that seam in one change.

A pipeline calls `begin`, `count`, `end`, and `note` on the console. It does not add a phase, a unit, or a note topic for one package. Progress reporting is `docs/progress-reporting.md`. Synthetic `matmul2d` dtype rates are `docs/synthetic-matmul2d.md`.

A seam task may edit `language_pipeline.py`, `embeddings_pipeline.py`, `media_pipeline.py`, `bulk_media_pipeline.py`, `media_memory.py`, `memory.py`, `mcp_server.py`, `response_chain.py`, `schedule.py`, and `pipelines.py`, and the listener, the registry, and the console. It does not edit another package to do that.

### Algorithms

Every equation comes from a public paper, spec, or vendor document, then maps onto a Metal op an M5 Pro with 48 GB runs. Another repository's source, tests, comments, and design notes are not a reference. Score a formula on this package's own forward. An int4 argmax is not evidence the equation is right. Check the BF16 shader dot of the checkpoint values. Record a package citation in that package's `ARCHITECTURE.md`, and a process citation in `REFERENCES.md`. The as-built form goes in that package's `ARCHITECTURE.md`, or in the root `ARCHITECTURE.md` when the change is the listener, the registry, or the console.

A missing kernel stays missing. A host GEMV or a CPU matmul is not a stand-in.

A weight file the forward scans is read sequentially into one resident buffer. A table the forward touches by row stays on SSD, and open does not map that file.

### Quantize

Quantize keeps the checkout read streaming. One reader walks each shard in file order, in large sequential spans, and the next span is read while workers quantize the span already in memory. Workers do not read the file, and the same byte is not read twice. A choice that needs every score takes one more scan of that same shape. A restart continues at the last finished span, and a span whose digest does not match is rewritten. Do not walk the file on one thread, seek once per tensor, or open a second reader on the same file.

### Command buffers

A command buffer comes from `memory.command_buffer`. `memory.retire` drops it after the GPU has finished it. Clearing a Python list is not that retire, and `commandBuffer()` on the queue is not that constructor. The open owns one command queue. A new queue leaks a Metal context.

A buffer may stay in flight while the host encodes the next one. Retire it once the next consumer has waited it out. Call `waitUntilCompleted` on that buffer before `memory.retire`. A status read is not that wait. Do not keep every buffer from a generation. The factory autorelease is drained when the buffer is created, and the caller still holds it. Do not drain that pool while the GPU is still running the buffer.

A fence, a `setBytes` pointer, and any other object the encoder names stay reachable until retire. `memory.handoff` is the fence between two encoders, including the fence between layers. Allocating a new fence on every layer exhausts the device context even after those objects are released. A fence this package allocates for a different wait is held with the command that updates it and dropped at retire.

### Model switch

One chat or media package is resident. A request that names a different folder or package closes that runtime before the next one opens. The same folder stays resident until `model_ttl_seconds` after the request that used it returns (default 900; `0` closes when the request returns), including when the request spells that public id with hyphens instead of underscores. The row's `ttl_seconds` replaces that wait when the row sets it. A row that omits the field uses the settings value. A paused media job leaves the wait unarmed. A spelling that matches more than one row stays unknown.

`close` returns only after that package's device memory is released. That includes its key/value cache, prefill workspace, decode path, command queue, and open record. A prefix flush may finish first. After `close` returns, the previous runtime holds no Metal buffer. Retire in-flight command buffers before that release. A command that still holds a span keeps the release from finishing.

Spans for one runtime share one owner string. The string is the flag stem, a colon, and `id()` of the object `open_runtime` returns, taken once when that runtime opens. The example shape is `example-model:1`. `allocate`, `upload`, and `sweep` use that string. A cache, a codec, or a probe in that package passes the same string. `open_runtime` receives `owner` when its signature includes that parameter. A package that omits the parameter keeps the `id()` string. `mint_owner` supplies the listener's string. The listener records every owner that gained a span during `open_runtime`, and `runtime._owner` when that attribute is a string. It sweeps those strings after `close`. An `open_runtime` that raises sweeps every owner that appeared during the call. A command outside `favlo serve` uses the same format, and that session's `close` sweeps the string before the command returns.

### Pass

This rule is critical. A pipeline passes only when the text it generates is grammatical and coherent. A tok/s line, an exit code, a finite tensor, or a finished harness leaves a broken reply as a failure. Do not record that run as a pass. Revert the kernel, the quant, or the sampling change that produced it.

### Checks

A command that uses the GPU in its own process takes the machine lock. The procedure is the smoke-testing skill. Do not copy those commands here. A listener harness uses `attach` and does not take the lock.

### Tokenizer

`Tokenizer.from_file` runs once per checkpoint in the process. Encode and decode use the stored object.

Marker ids that do not depend on the request are computed once.

A child process loads once inside that process.

The cache is per package. The miss path takes a lock.

A quantize command and a harness may load the file once for that command.

## Language

A served language model inherits `LanguagePipeline`. A language-pipeline setup change loads the language-setup skill.

### Sampling

`sampling.py` is the checkpoint card. Registration copies it onto the registry row, and that copy is the only read of the package card. A completion reads the row on the selection: `sampling` when it is set, otherwise `variants` at `variant` or `default_variant`. A suffix is a key in that row. The request path does not branch on `thinking` or `instruct`, and it does not fill a missing rate from `sampling.py`. A missing card fails the request. `sampler_for` is that read.

A sampling field on the request body replaces that field for the call. The row is unchanged. Changing effort does not swap the card. An effort the card does not name maps onto a named effort. A penalty the card leaves at identity is not applied a second time.

### Token limits

A completion cap is loaded from the registry. The selected variant's `max_tokens` wins, and the row's `max_tokens` is the fallback. The request path reads that value on the selection. It does not keep a package default, and it does not read `settings.json`. A request `max_output_tokens` or `max_tokens` replaces the registry value for that call. A row and variant that omit `max_tokens` do not cap the completion. Decode stops on a stop id or at the last context position.

### Algorithms

Allocate the input path and the output path first. The input path is the key/value cache and the prefill workspace. The output path is decode. An expert atlas, a staging buffer, and a scratch buffer the forward can rebuild receive what remains. When a formula needs more device memory, leave those three allocated, name another module to drop, and say which bytes it returns. NumPy stays off prefill, decode, routing, and sampling. The sampled token id may come back as bytes.

### Model switch

The served context is the maximum a prompt may use. A prompt inside that maximum that does not fit the cache allocated at open grows that cache from the ledger and then prefills. A prompt past the maximum is rejected. Do not shrink the cache while a request is in flight.

A language package with a key cache uses the shared prefix session. Load prefix-caching before wiring it. Another package's adapter, region names, and pack functions are not a reference.

### Thinking

A language package that emits a trace writes that text on the finished reasoning item as a `summary_text` part. The same text may also sit in a `reasoning_text` content part and in `encrypted_content`. An in-progress item may open with an empty summary. The done item and the stored output item carry the trace. A client that keeps the turn's thinking reads that summary, so an empty summary drops the block from the chat.

A call that starts before the trace closes ends the trace and is a real call. `preserve_thinking` keeps earlier traces in the prompt when it is true, and clears them before encode when it is false. The request body wins. When the field is omitted, the package default applies.

### Tokenizer

A Jinja template is read and compiled once per checkpoint. `encode_chat` renders that template.

## Embeddings

A served embedding model inherits `EmbeddingsPipeline`. An embeddings request does not close the resident runtime. It opens its own process for that request without waiting on a memory hold or on `wait_released`, does not take that hold while it loads or unloads, and closes when the request returns.

An embeddings runtime holds the tokenizer for the open. `encode` does not call `from_file`.

## Media

A served interactive media package inherits `MediaPipeline`. A served video package inherits `BulkMediaPipeline`. An image, video, music, or voice package may place several kernels of one generation in one command buffer.

A media runtime holds the tokenizer for the open. `encode` does not call `from_file`.

### Preemption

An image, video, or music package reads preempt at each stage boundary, after the Metal command already submitted has finished. A chat or an embeddings request sets `preempt` and the media package closes that device. On preempt, save the finished stage in a host checkpoint, leave the job in progress with the same id, and return. `close` then releases the device so the chat or embedding model can allocate. The listener calls the same handler again after those higher requests. The handler loads that checkpoint and continues. Cancel drops the checkpoint and does not resume. Device buffers do not survive `close`. A value the next stage needs is in the host checkpoint, kept in that package.
