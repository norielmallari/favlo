# Coding agent

The matrix is one cell per combination the pipeline actually has. Exit 0 on every cell is the pass. A stream error fails that cell. Run the cells one at a time through the smoke-testing skill's listener attach. Do not name a model id in this file.

Thinking is both cards. When that package's sampling lists both a thinking card and an instruct card, run `--thinking off` and `--thinking on`. One card runs once.

Vision follows the pipeline. When it embeds an image, each cell runs once with `--vision` and once without it. Otherwise omit the flag. `--video` is one extra cell, not an axis: thinking off and store off. The clip is `tests/assets/favlo-horse.mp4`. It is shorter than half a second, so that cell samples at 8 frames per second.

Store is both values. Each cell runs `--store off` and `--store on`.

Preserve-thinking follows the checkpoint. When the base model has a preserve-thinking switch, each cell runs `--preserve-thinking off` and `--preserve-thinking on`. When the template has no switch, omit the flag.

MTP stays out of this matrix. Add `--mtp on` only when the operator asks for the draft axis, and then repeat the cells above with that flag. A pipeline without a draft block omits `--mtp`.

With `--thinking on`, every model call returns reasoning as more than one delta.

```text
uv run python -m favlo.smoke_lock attach --pipeline <id> --command coding -- uv run python -m harness.coding --model <id> --thinking off --store off --preserve-thinking off
uv run python -m favlo.smoke_lock attach --pipeline <id> --command coding -- uv run python -m harness.coding --model <id> --vision --thinking on --store on --preserve-thinking on
uv run python -m favlo.smoke_lock attach --pipeline <id> --command coding -- uv run python -m harness.coding --model <id> --video --thinking off --store off --preserve-thinking off
```

The first line is one cell for a pipeline with no vision and a preserve-thinking switch. The second line is one cell for a pipeline that embeds an image. Fill the product of the axes above. Do not add `--mtp` unless the operator asked for it.
