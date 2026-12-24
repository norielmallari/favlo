# Qwen4-35B-A3B

This package is the Qwen4-35B-A3B language pipeline. It does not import another pipeline.

- Quantize writes sequential files and opens them with ``pread`` in 8 MiB chunks.
- ``resident.bin`` and ``experts/images.bin`` are one forward scan into shared memory.
- ``ngram.bin`` stays on SSD. A request reads only the rows its token ids name, and a host cache keeps the ones that still fit. The served row is fp16. A pack whose stride is 132 still opens as fp8.
- ``vision.bin`` and ``mtp.bin`` are read when that request needs them. The tower counts a ``vision`` row as each command buffer finishes. Vision linears and attention windows are NAX ``matmul2d``.
- A pack whose expert widths are all 4 uses the pure-fp4 expert kernels, stores ``self_attn.o_proj`` as fp8, and registers ``fp8_e4m3`` keys and values. A mixed pack keeps ``gemv_mixed_x4``, fp16 ``self_attn.o_proj``, and ``half`` keys and values. That mixed decode kernel stages the activation for 32 rows. Mixed prefill pads an fp4 group to 64 rows and an fp8 group to 32.
- The packed folder belongs on the SSD that holds ``~/.favlo/models``.
- ``quantize`` writes nearest fp4. ``models foem-turns`` stores the root ``foem_turns`` cap. ``models foem-replay`` stores the root ``foem_replay`` count, default 64. Serve writes each finished turn under ``~/.favlo/telemetry/<folder>/turns/``. ``foem`` replays the newest turns up to that count, folds each layer's Grams in memory, and rewrites fp4 experts. ``--turns`` replaces the count for one run. An empty store or a zero token count stays nearest.
- Registration copies ``sampling.py`` onto the registry row and writes ``preserve_thinking`` true. The checkpoint template keeps earlier traces when that field is omitted. A completion reads the row. An omitted output cap reads ``max_tokens`` from the selected variant, then the row, and a missing value does not cap the completion. A sampling field on the request replaces that field for the call. A request seed does not. The request path does not read ``VARIANTS``.
- Windows serve loads the CUDA pack ``Qwen4-35B-A3B-int4``. Experts are nearest int4 in host memory, with a device cache of recent images. Language and vision linears are nearest int8. Keys and values are int8. Prefill walks chunks of 128 and runs those linears as GEMM. Sparse QSA keeps indexer top-k and the attend list on the device. ``setup`` writes that pack. ``kernels`` compiles ``engine.dll``. A still is capped at 8192 patches.
