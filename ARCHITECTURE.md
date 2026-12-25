# Favlo architecture

- One model is one pipeline: `favlo serve` listens with nothing loaded, and a new `favlo serve` stops another listener on that address and any pipeline process before it listens.
- The `model` field on `POST /v1/responses` loads one registry row, while `auto` is not a row and `~/.favlo/settings.json` maps `default` and `coding` to aliases, with `auto.tools` listing the tool names for each task and `auto.reasoning_effort` the effort that replaces the request for that task.
- The latest listed call selects that task, any other call or a turn with no tool call uses `default`, and the pipeline then runs as that alias.
- Every served language pipeline answers that route through `handle_responses`, and `POST /v1/chat/completions` is translated on the listener (`chat_to_responses` and `ChatWire` in `favlo.responses`) into that same path because pipelines do not implement Chat Completions. A request `reasoning.effort` or chat `reasoning_effort` of `off` is rewritten to `none` before the pipeline reads the body.
- A chat record and a media record are not resident together, and an embeddings record opens beside the resident model and stays warm for `embeddings_ttl_seconds` after the request returns (`0` closes immediately).
- A pipeline does not import another pipeline. A shared library that has no typed `pipeline` export is not a served pipeline.
- Quantize and the other non-serve commands require `favlo --<pipeline>`, a pipeline command does not generate, and `favlo media` is that call.
- `GET /props` and `GET /v1/props` report `modalities.vision` and `default_generation_settings.n_ctx` for one registered language or embeddings id and do not load that model.
- This file is the map and the write set: it wins for the listener, the registry, the console, and which files an agent may edit, and a pipeline note wins for that pipeline's records, cache, and kernels.
- A measured research remainder stays at `docs/<pipeline>/research/<slug>.md` and is indexed from [RESEARCH.md](RESEARCH.md), Active models holds protocol-complete synthetic rates, and Historical and Media hold the other claims.

## Map

| Area | Code | Note |
|---|---|---|
| Command discovery | `src/favlo/cli.py` | This file. The command scans plugin roots (`pipelines/` plus `pipeline_roots` in settings and `FAVLO_PIPELINE_ROOTS`) for `<id>/<runtime>/` packages that export a typed `pipeline`, and adding a runtime does not edit `cli.py`. |
| Listener and daemon | `src/favlo/listener.py`, `src/favlo/daemon.py` | [docs/serve.md](docs/serve.md) |
| Persona and configuration tools | `src/favlo/persona.py`, `src/favlo/config_tools.py` | [docs/ai-assistance](docs/ai-assistance/README.md). The persona is the horse, and Favlo web stores it on the Favlo agent and enables the configuration tool group there. |
| Console | `src/favlo/console.py` | [docs/console.md](docs/console.md) |
| Registry | `src/favlo/registry.py`, `~/.favlo/models/registry.json` | This file |
| Prefix store | `src/favlo/prefix.py` | [docs/prefix.md](docs/prefix.md) |
| Memory | `src/favlo/memory.py` | The serve process keeps the ledger: a pipeline child allocates its own Metal buffers, reports each span on the worker pipe, and asks the serve process for the budget whenever it sizes a working set. The answer is reclaimable pages plus the live, pending, and returning bytes of every child of this daemon, with a `--max-memory` cap applied. After a child exits, the ledger waits until those pages are reclaimable, a count that stops rising leaves the bytes as returning, a later rise in that count drains those returning bytes, and a buffer copy uses one blit queue and drains the autorelease pool before it returns. |
| Pipeline lifetime | `src/favlo/pipelines.py` | Chooses the request in service and the runtime that serves it. [docs/serve.md](docs/serve.md) |
| First-run setup | `src/favlo/setup.py` | [docs/guides/models.md](docs/guides/models.md) |
| Harness | `harness/` | [docs/harness.md](docs/harness.md) |

Shared code is `src/favlo/`.

- `Pipeline` in `pipeline.py` is the daemon call, and `LanguagePipeline`, `EmbeddingsPipeline`, `MediaPipeline`, and `BulkMediaPipeline` extend it.
- A served language model inherits `LanguagePipeline`: `has_vision` defaults to false, a request that carries an image or a video returns before `present` when the method is false, and a package that embeds a still overrides it. `favlo.media_input` reads that part: a `data:` URL, raw base64, a public `http` or `https` URL, or a stored `favlo://` URI of the matching kind. An image part accepts `favlo://images`, a video part accepts `favlo://videos`, and `file://` is refused. The request and the stored chain keep the URI. `favlo.still` decodes that still to uint8 RGB or RGBA, and the tower reads those planes.
- A served embedding model inherits `EmbeddingsPipeline`, a served image, music, or voice pipeline subclasses `MediaPipeline` and sets `kind`, `id_prefix`, and `object_name`, and a served video pipeline subclasses `BulkMediaPipeline` the same way.
- None of those classes run a forward, name stages, or branch on the pipeline, a failed pipeline inherits none of them, and a kernel does not branch on the pipeline.
- A new abstract method on `Pipeline` updates every subclass of every seam in that same change, and a new abstract method on one seam updates every subclass of that seam.
- A pipeline task does not change `src/favlo/` to reach into another runtime, and a pipeline imports the prefix store and adapts its own buffers.
- The pipeline manager passes `owner` into `open_runtime` when that function accepts it and `mtp` when that function accepts it, a row that omits `mtp` passes false, and it records the owners created during that open and sweeps them after `close`.
- An open that raises sweeps the owners that appeared during the call, and a crash sweeps that pipeline's owners.

`POST /mcp` is the FastMCP media queue.

- An MCP still field accepts a stored `favlo://` URI and an absolute `file://` URI. An MCP generate result sets `mediaUri` to that `favlo://` URI and `fileUri` to the `file://` path. `POST /v1/dispatch` and `favlo media` keep `mediaUri` as `file://`.

- The pipeline manager admits requests through the queues in `schedule.py` — embeddings, then chats that have not started, then interactive media, then bulk — and those ranks are the admission fields on `LanguagePipeline`, `EmbeddingsPipeline`, `MediaPipeline`, and `BulkMediaPipeline`.
- A chat or an embedding preempts interactive media and bulk, an interactive media waiter preempts bulk, and `preempt` stays set until the higher deque that armed it is empty.
- A chat whose client leaves before the model is opened does not open a runtime, and a chat that leaves without a reply is not reported as a pipeline failure.
- After a chat releases, a one-second debounce keeps media and bulk from admitting so the next model call (the reply to a tool result) can reuse the resident language model.
- After bulk is preempted, bulk stays out for `bulk_debounce_seconds` in `settings.json` (default 60), a later chat, embedding, or interactive media request restarts that wait, and interactive media is not held by it.
- An embeddings request sets `preempt` on interactive media and bulk, does not wait on a memory hold, and does not call `memory.wait_released` before it opens.
- `reload` drops every waiter in every queue so a waiter does not run, the request that holds the GPU is cancelled, and the runtime closes.
- The pipeline manager checkpoints the media task and closes its device before the chat model allocates, resumes that same task only after the higher deques have drained, and `POST /v1/dispatch` returns the shared media pack.
- `favlo media --pipeline <id>` calls that route on a listener that is already up: the listener is the socket, and `pipelines` chooses the request in service and the runtime that serves it.
- One chat or media process stays resident, the next exclusive process is spawned after `memory.wait_released()`, and SIGINT and SIGTERM on the daemon are forwarded to each pipeline process.
- An embeddings process opens beside the resident without that wait, does not take the scheduler memory hold while it loads or unloads, and stays warm for `embeddings_ttl_seconds` in `settings.json` (default 60; `0` closes when the request returns).
- The resident chat or media process stays for `model_ttl_seconds` in `settings.json` after the request that used it returns (default 900; `0` closes then). A registry row may set `ttl_seconds` for that folder. A row that omits it keeps the settings value. The next request for that resident starts the wait over, a paused media job leaves it unarmed, and the timer closes only the folder it armed.
- Dropping the resident does not release that parked child, and a warm-release marker that names an embeddings resident only closes that same embeddings folder, so a later language load is not swept by a stale timer.
- `close` halts every registered process, the next exclusive call waits until the ledger says those pages are released, and a reclaimable count that stops rising ends that wait and leaves the bytes still missing from that count as returning, so the next open counts those pages once.
- A pipeline crash fails the running job and leaves the daemon up, and `POST /mcp` stays up with none loaded because it does not own chat history or tools (Favlo web owns those).
- A terminal `favlo serve` is the daemon and does not keep a session, and a pipeline writes a reply and does not see a socket.
- `json` finishes one object and that object is encoded before the call returns, while `begin_events`, `event`, and `done` are one server-sent stream.
- Idle streamed Responses keep the socket with the same sse-starlette ping comments MAF AG-UI uses (`: keepalive` every 15 seconds), and `stopped` is true when that client has gone.
- Telemetry is one JSON event per line: the pipeline process forwards those events to the daemon, pipelines report through `begin`, `end`, and `note` on `favlo.console`, that process paints them as they arrive, and Pretty folds one request burst into one durable line.

`python -m favlo.smoke_lock run` is how a pipeline test takes the GPU and gives it back.

- It closes the resident model when no request is open, runs the command, and resumes chat when that command exits, and `release` is the same resume.
- `attach` does not take that lock: it reuses `127.0.0.1:8129`, starts the daemon only when that port is closed, and stops it only when this call started it.
- When the named id is the resident folder and that pipeline's sources are newer than that worker, `attach` closes the model first; a hyphen and an underscore in that id are the same folder, and a different folder closes even when both rows use one pipeline.
- The listener closes a resident worker on the next request when that pipeline's sources are newer than the worker, then loads it again, and the daemon stays up.
- The recorded pid is the invoking shell, `uv` and `python` are not that owner, and a command started from a shell that already holds the lock leaves the file in place and does not release it.
- Image, video, and music bytes stay on disk: the uncompressed AVI is `~/.favlo/videos/<id>.avi`, the MP4 is `<id>.mp4` beside it encoded from that AVI, and `video_ttl_seconds` in `settings.json` (default 86400) is how long it stays, with a sweep at startup and after each stored clip deleting a file older than that.
- The uncompressed RGB is `~/.favlo/images/<id>.rgb` and the PNG is `<id>.png` beside it, encoded from that file at the request's zlib level, with standardized metadata at `images/<id>.png.json` (semantic fields plus a nested `generation` object for the seed, prompt, model, `startdatetime`, `enddatetime`, and other parameters).
- `startdatetime` is when the job opened and `enddatetime` is when the file was stored, both UTC, and a resumed job keeps the original start.
- Video uses `<id>.mp4.json` beside `videos/` and music and voice use `<id>.wav.json` beside `audio/`; an omitted seed is a random integer, and a resumed job keeps the seed it drew.
- `image_ttl_seconds` defaults to 432000 and uses the same sweep; music and voice clips share `~/.favlo/audio/<id>.wav`, the MP3 and FLAC are encoded from that WAV, a music sweep touches `music_` ids and a voice sweep touches `voice_` ids, and `music_ttl_seconds` and `voice_ttl_seconds` each default to 86400.
- A client reads a stored file with `resources/read`, a path under `/v1/images`, `/v1/videos`, or `/v1/audio` is 404, and the listener note is [docs/serve.md](docs/serve.md).

## Runtimes

Each runtime is a separate write set, and an agent developing one runtime edits that set and leaves the others untouched.

| Pipeline | Package | As-built note |
|---|---|---|
| `qwen4_35b_a3b` | `pipelines/qwen4_35b_a3b/portable/` (`metal41`, `cuda`) | [docs/qwen4_35b_a3b/README.md](docs/qwen4_35b_a3b/README.md) |
| `qwen38_27b` | `pipelines/qwen38_27b/metal41/` | [docs/qwen38_27b/README.md](docs/qwen38_27b/README.md) |
| `qwen36_35b_a3b` | `pipelines/qwen36_35b_a3b/metal41/` | [docs/qwen36_35b_a3b/README.md](docs/qwen36_35b_a3b/README.md) |
| `inkling_2_mini` | `pipelines/inkling_2_mini/metal41/` | [docs/inkling_2_mini/README.md](docs/inkling_2_mini/README.md) |
| `qwen35_4b` | `pipelines/qwen35_4b/metal41/` | [docs/qwen35_4b/README.md](docs/qwen35_4b/README.md) |
| `bge_m3` | `pipelines/bge_m3/metal41/` | [docs/bge_m3/README.md](docs/bge_m3/README.md) |

A media pipeline is `pipelines/<pipeline>/<runtime>/` and is registered by its module.

| Pipeline | Package | As-built note |
|---|---|---|
| `klein_4b` | `pipelines/klein_4b/metal41/` | [docs/klein_4b/README.md](docs/klein_4b/README.md) |
| `wan22_ti2v_5b` | `pipelines/wan22_ti2v_5b/metal41/` | [docs/wan22_ti2v_5b/README.md](docs/wan22_ti2v_5b/README.md) |
| `ace_step_15_turbo` | `pipelines/ace_step_15_turbo/metal41/` | [docs/ace_step_15_turbo/README.md](docs/ace_step_15_turbo/README.md) |
| `voxcpm2` | `pipelines/voxcpm2/metal41/` | [docs/voxcpm2/README.md](docs/voxcpm2/README.md) |

- Wan TI2V shares the umT5 pack library in `pipelines/umt5_xxl/metal41/`: that package is not a CLI pipeline, `favlo --wan22_ti2v_5b umt5` downloads and packs it, registry `parts.umt5` points at the shared directory under `~/.favlo/models/`, and the note is [docs/umt5_xxl/README.md](docs/umt5_xxl/README.md).
- Layout is model → runtime: `pipelines/<pipeline>/<runtime>/` is the importable package (`import qwen35_4b.portable`), and runtimes are `metal41`, `cuda`, and `portable`.
- A model that ships `portable/` is loaded from that package, `metal41` and `cuda` under that model are device packages, and a registry row that still names `metal41` loads `portable` when that package exists.
- `qwen35_4b.metal41` also exports that portable pipeline so a listener that still imports the device name serves the same object, and the model directory name is the pipeline id and the CLI flag stem.
- The entry package exports `pipeline` typed as a `LanguagePipeline`, `EmbeddingsPipeline`, `MediaPipeline`, or `BulkMediaPipeline`; a language or embeddings `pipeline` mirrors its `sampling.py` card on typed class members (`variants`, `default_variant`, `context_length`, …), and registration still path-loads `sampling.py` so it does not import Metal.
- The write set for one backend is `pipelines/<pipeline>/<runtime>/`, `docs/<pipeline>/`, and tests that import only that package; a new runtime under an existing model adds `pipelines/<pipeline>/<runtime>/` and does not edit another model's tree, and extra plugin roots are path lists in settings / env (not registry `pipeline_root`).
- A CUDA backend for the same model is `pipelines/<pipeline>/cuda/`, and a missing or unknown `runtime` is an error.
- Install from the checkout with `uv sync --extra dev`: Metal is a Darwin-only root dependency, each runtime may declare further deps in `pipelines/<id>/<runtime>/pyproject.toml`, and portable customs that need OpenCV use `uv sync --extra cv`.
- Parked and failed pipelines are not in the actively developed tree, and measured claims that remain are under [docs/research/history/](docs/research/history/) and say the source exists only in git history.
- Tests for the listener, the registry, and the console live in `tests/test_cli.py`, `tests/test_server.py`, `tests/test_registry.py`, and `tests/test_console.py`, and a pipeline's tests do not import another pipeline.

## Registry

- `~/.favlo/models/registry.json` is gitignored, and a row stores the folder, `directory` (the quantized record that was written), the pipeline id, `runtime`, an alias, the BF16 source path, the key/value mode, the resident percent, `context_length`, `mtp`, `mtp_depth`, `enable_thinking`, optional `reasoning_effort`, optional `preserve_thinking`, and the sampling card copied from that pipeline's `sampling.py`.
- A package with no variants stores that card on the row and `GET /v1/models` lists only the bare id, while a package with variants stores each suffix and does not also store the card on the row.
- A row that omits `mtp` does not draft, a row that omits `mtp_depth` uses 3, a row that omits `preserve_thinking` leaves it off, a request that sets the field overrides the row, and a chat request that sets either field overrides the row.
- A row may store `parts`, named quantized directories such as `umt5`, `high`, and `low`; `serve` opens `directory` and passes `parts` to a runtime that accepts them, and a row that omits `directory` opens `~/.favlo/models/<folder>`.
- `runtime` is `metal41`, `cuda`, or `portable`; code discovery uses checkout `pipelines/` plus `pipeline_roots` in settings and `FAVLO_PIPELINE_ROOTS`, registry `pipeline_root` is not the load path, and `serve` imports `{pipeline}.{runtime}`.
- A row that omits `context_length` uses 131072, the stored names are the `:suffix` ids, and a bare model id selects no sampling suffix: when the row stores the sampler that bare id uses those fields, otherwise the pipeline applies its default sampling card or the card the request selects.
- A suffix is a sampling preset only, and thinking follows OpenAI request fields, else `enable_thinking` / `reasoning_effort` on the row. Each pipeline call carries that request's selection, so a later suffix on the same resident folder uses that row.
- `serve` does not register a record it finds on disk and a fresh tree has no rows; `GET /v1/models` lists every registered language and embeddings row from `registry.json`, including each sampling suffix that row stores and `context_length` on each object, and the list does not import pipeline packages.
- A media row is omitted, and `GET /v1/models/{id}` for that id is 404.
- `POST /v1/embeddings` loads the pipeline that defines `handle_embed`: the request waits until the open chat completion returns, does not set `preempt`, and does not close the resident model, and its process closes when the request returns.
- A chat that has not started waits while an embeddings request is queued or running.
- `media` stores default folder ids for `image`, `i2v`, `t2v`, `music`, and `voice`: the first registered row for a kind fills an empty key, and a later read fills a key that is still empty and saves it.
- `embeddings` stores the folder id `POST /v1/embeddings` uses when the body omits `model`: the first registered row whose pipeline defines `handle_embed` fills an empty key, and a later read fills a key that is still empty and saves it.

## Layout

```text
pipelines/<model>/metal41/   Metal 4.1 implementation package for that model
pipelines/<model>/cuda/      CUDA implementation when that backend exists
pipelines/<model>/portable/  Host / portable implementation (no Metal or CUDA toolkit)
src/favlo/              process entry; the pipeline manager loads the pipeline a request names
  cli.py                discovers model packages across plugin roots; a new model does not edit this
  web_host.py           starts the web API and the Expo app; it does not start the listener. It does not start when the registry has no language model. The first run stores that registry model as the application default
  registry.py           folders, aliases, pipelines, and sampling variants
  listener.py           the socket; a terminal runs this process
  device_client.py      device code, device token, worker heartbeat and job pull
  http_app.py           ASGI routes for chat and MCP; writes the reply the pipeline manager returns
  schedule.py           embeddings, chats, interactive media, and bulk; the pipeline manager admits through them
  pipeline.py           daemon call every served seam extends
  language_pipeline.py  disconnect shell a served language model inherits
  embeddings_pipeline.py list object a served embedding model inherits
  media_pipeline.py     interactive media shell; a subclass sets kind, id prefix, and object name
  bulk_media_pipeline.py lowest media rank; served video handlers inherit it
  mcp_server.py         FastMCP media queue, Tasks, and favlo:// reads
  reply.py              the object a pipeline writes; the server turns it into HTTP and fills chat usage
  responses.py          Responses helpers; listener Chat Completions translation (`chat_to_responses`, `ChatWire`, `ResponseWire`)
  auto_route.py         public id `auto`; the tool calls on the turn select the alias the pipeline opens
  usage.py              OpenAI token fields on a chat completion, including max_prompt_tokens
  daemon.py             spawn and stop the listener on this host; no pipeline imports
  processes.py          process list and worker start time for Darwin, Windows, and Linux
  console.py            status row; no pipeline imports
  host_progress.py      CPU consumer between the GPU thread and the console queue
  progress.py           sanitizes one raw progress event before the console paints it
  chat_client.py        Agent Framework chat client; reasoning stays on reasoning_content. It keeps max_prompt_tokens and leaves older messages out at half that cap
  persona.py            horse persona
  config_tools.py       configuration tool group for the web
  prefix.py             SSD prefix store; positioned reads and writes on each host
  memory.py             device, placement heaps, and span handles; Darwin reclaimable pages, Windows available physical memory; the pipeline manager sweeps an owner on close and on crash
  memory_notes.py       ~/.favlo/memory.db for MCP remember, recall, and forget
  pipelines.py          the request in service, the runtime that serves it, and that runtime's owners
  setup.py              empty-registry download; Metal on Darwin, a CUDA device on Windows
  logs.py               text logs; RotatingFileHandler rolls each file at settings.json log_max_bytes
  videos.py             stored AVI and the MP4 encoded from it; video_ttl_seconds moves an older clip to Trash
  images.py             stored RGB and the PNG encoded from it; image_ttl_seconds moves an older pair to Trash
  music.py              stored WAV and the MP3 or FLAC encoded from it; music_ttl_seconds moves an older clip to Trash
  voice.py              stored spoken WAV and the MP3 or FLAC encoded from it; voice_ttl_seconds moves an older clip to Trash
  trash.py              move into the system Trash; NSFileManager on Darwin, the Recycle Bin on Windows
web-api/                FastAPI process for favlo web, package web_api. The note is web-api/README.md
web-spa/                Expo web app. The note is web-spa/README.md
harness/                file agent, coding agent, needle agent, worktree agent, chat agent, and the three benchmarks
docs/                   as-built notes; see docs/README.md
```

- Probe, matmul, kernels, bf16, complete, and quantize stay on that pipeline's flag (`favlo --qwen38_27b quantize`, and the same flag for the other commands), and the listener runs one request.
- An image, video, music, or voice pipeline may place several kernels of one generation in one command buffer and may fuse those kernels.
- Prefill, decode, and the calibration prefill are Metal shaders, a missing kernel stays missing, and the Neural Engine may run a module.

## Commands

```text
uv sync --extra dev
uv run pytest
uv run favlo serve
uv run favlo web
uv run favlo --qwen38_27b quantize
uv run favlo --qwen36_35b_a3b kernels
uv run favlo --qwen36_35b_a3b quantize
uv run python -m harness.file_agent --base-url http://127.0.0.1:8129/v1 --workspace ./note-workspace
uv run python -m harness --model qwen38_27b
uv run python -m harness.benchmarks --model qwen38_27b
uv run python -m harness.coding --model qwen38_27b
uv run python -m harness.needle --model qwen36_35b_a3b --tokens 65536
uv run python -m harness.needle --model qwen36_35b_a3b --tokens 65536 --mode retrieve --depth 0.5
uv run python -m harness.worktree --model qwen36_35b_a3b
uv run python -m harness.image_smoke_agent --pipeline klein_4b --tool generate_image
uv run python -m harness.image_persona --pipeline klein_4b --tool generate_image
uv run python -m harness.video_smoke_agent --pipeline wan22_ti2v_5b --tool generate_video_t2v
uv run python -m harness.media_pipeline
uv run python -m harness.language_pipeline
uv run python -m harness.voice_smoke_agent --pipeline voxcpm2 --tool generate_voice
uv run python -m harness.music_long_agent --pipeline ace_step_15_turbo --tool generate_music
uv run python -m harness.embeddings_agent
uv run python -m harness.server status
```

What the harness scores is [docs/harness.md](docs/harness.md), and a pipeline's quantize, probe, and matmul commands are that pipeline's note.
