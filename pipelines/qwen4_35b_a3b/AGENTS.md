# Qwen4-35B-A3B

This package is the Qwen4-35B-A3B language pipeline. It does not import another pipeline.

- Quantize writes sequential files and opens them with ``pread`` in 8 MiB chunks.
- ``resident.bin`` and ``experts/images.bin`` are one forward scan into shared memory.
- ``ngram.bin`` stays on SSD. A request reads only the rows its token ids name, and a host cache keeps the ones that still fit. The served row is fp16. A pack whose stride is 132 still opens as fp8.
- ``vision.bin`` and ``mtp.bin`` are read when that request needs them. The tower counts a ``vision`` row as each command buffer finishes.
- The packed folder belongs on the SSD that holds ``~/.favlo/models``.
- Registration copies ``sampling.py`` onto the registry row and writes ``preserve_thinking`` true. The checkpoint template keeps earlier traces when that field is omitted. A completion reads the row. An omitted output cap reads ``max_tokens`` from the selected variant, then the row, and a missing value does not cap the completion. A sampling field on the request replaces that field for the call. A request seed does not. The request path does not read ``VARIANTS``.
