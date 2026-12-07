# Coding agent

The matrix is one cell per capability the pipeline actually has. Exit 0 on every cell is the pass. A stream error fails that cell. Run the cells one at a time through the smoke-testing skill's listener attach. Do not name a model id in this file.

Thinking comes first. When that package's sampling lists both a thinking card and an instruct card, run `--thinking on` and then `--thinking off`. One card runs once.

Vision follows the pipeline. When it embeds an image, every cell passes `--vision`. Otherwise omit the flag.

MTP is its own axis. When the pipeline has a draft block, each thinking cell runs `--mtp off` and then `--mtp on`. A pipeline without a draft block omits `--mtp`.

`--store` and `--preserve-thinking` stay off. The contract inside the run already checks those paths. With `--thinking on`, every model call returns reasoning as more than one delta.

```text
uv run python -m favlo.smoke_lock attach --pipeline <id> --command coding -- uv run python -m harness.coding --model <id> --thinking on --mtp off
uv run python -m favlo.smoke_lock attach --pipeline <id> --command coding -- uv run python -m harness.coding --model <id> --vision --thinking on --mtp on
```

The first line is the thinking cell for a pipeline with no vision and no draft block. The second line is the thinking cell for a pipeline that embeds an image and has a draft block. Fill the missing cells from the three axes above, thinking on before thinking off, and `--mtp off` before `--mtp on`.
