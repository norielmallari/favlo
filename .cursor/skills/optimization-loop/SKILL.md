---
name: optimization-loop
description: Optimize one Favlo language-model pipeline toward its prefill or decode ceiling. The keep-or-revert context is 32768 tokens. A keep needs higher decode utilization than the last kept probe and a faster prefill or a faster decode. Use when raising tok/s, closing a prefill or decode gap, or when the user asks for an optimization loop on a text model. Do not use for image generation time or music prompting.
---

# Language-model optimization

One language-model pipeline. An image pipeline uses [optimization-image](../optimization-image/SKILL.md). Music generation time uses [optimization-music](../optimization-music/SKILL.md). A music prompt uses [music-prompting](../music-prompting/SKILL.md). Read [ARCHITECTURE.md](../../../ARCHITECTURE.md) and that pipeline's `docs/<pipeline>/` note. Edit only that write set. Leave every other pipeline untouched.

The whole process is non-HITL. An attempt stops when the 32768 probe's prefill tok/s or its decode tok/s is higher than the last kept probe and the utilization median is higher. That increase is the keep. Do not stop an attempt at a fraction of a theoretical ceiling, and do not keep modifying toward one. Do not ask between a miss and the next modification. After the commit, start the next attempt. The operator stops the loop.

## 1. Ceiling

The ceiling is a computation on the designed kernels, not a rate from `serve`. Cache it in `docs/<pipeline>/ceilings.md` and reuse it when those kernels are unchanged.

Read that file first. If it records a ceiling and the designed kernels match the kernels named there, use the saved kernel ceiling. Do not recompute it.

Recompute when the file is missing or any designed kernel changed. For the phase being optimized (prefill or decode):

- Count the bytes the designed forward reads and writes for one token, including the attention window that kernel actually walks. Divide by the streaming bandwidth measured on an M5 Pro with 48 GB. That is the bandwidth ceiling.
- Time each designed kernel in its own command buffer, then wait. Compose one token from those isolated times. That is the kernel ceiling.
- Do not add `GPUStartTime` / `GPUEndTime` intervals that overlap across in-flight buffers.
- Do not edit production code to take the measurement. A missing kernel stays missing; do not substitute another forward.

Write the recomputed ceilings into `docs/<pipeline>/ceilings.md` in the same change as the kernels they describe. Name the kernels, the phase, the bytes, the bandwidth, and both ceilings. Do not invent a number. No hostnames, home directories, or volume paths.

A ceiling is the design bound for those kernels. It is not a stop. The bandwidth ceiling is the bound that kernel design is measured against.

## 2. Modify

Change this pipeline's kernels or the forward that launches them. Update `docs/<pipeline>/` in the same change when the kernels, records, or cache change.

Take the GPU with the smoke-testing skill before any command that compiles shaders, dispatches Metal, loads a checkpoint, or quantizes in this process. Do not copy those commands here. A harness that calls the listener uses `attach` from that skill and does not take the lock. Do not wrap that harness in `run`. Do not kill a serve the user left running.

## 3. Smoke

After a modification, run this package's checks, then load [smoke-testing](../smoke-testing/SKILL.md) and follow it. Stop the iteration on the first failure, fix it, and rerun from that step. Do not start agent smoke while a pipeline smoke is failing.

1. `uv run pytest` on the tests that import only this package.
2. The smoke commands this pipeline's `--help` lists, in this order when present: `probe`, `matmul`, `kernels`.

```text
uv run favlo --<pipeline> probe
uv run favlo --<pipeline> matmul
uv run favlo --<pipeline> kernels
```

3. After those pass, the smoke-testing skill's pipeline smoke, then the coding agent. Do not run the file agent.

```text
uv run python -m harness.coding --model <pipeline>
```

The keep-or-revert probe runs before the coding agent. It is one prompt of 32768 tokens, decode filled to 128, thinking off, and MTP off. Temperature stays 0. The baseline is the last kept probe on this pack: its prefill tok/s, its decode tok/s, and its utilization median. The first probe in a loop is that baseline and is not a change. Keep the change when the new utilization median is higher and at least one of prefill or decode is faster. A shorter prompt does not keep a change. Revert when utilization is not higher, or when both prefill and decode fail to beat the baseline, and do not run the coding agent for that attempt. After a keep, that probe is the baseline for the next change.

```text
uv run python -m harness.synthetic --model <pipeline> --thinking off --mtp off --tokens 32768 --decode 128 --warmup 0
```

Sample `Device Utilization %` from `ioreg -r -c AGXAccelerator` during that decode, about every 0.4 seconds. A tighter poll is not the reading. A sample taken while the prompt is prefilling, or while the device is between requests, does not count. Take the median of the decode samples. Drop an outlier, a sample at least 4 points from that median, and drop at most two. The median of the samples that remain is the utilization for this probe. There is no fixed utilization percent. The keep test in the paragraph above is the comparison with the last kept probe.

A harness that calls the listener uses `attach` and does not take the lock. After the 32768 probe keeps the change, run the coding agent above. After that command exits 0, run the synthetic agent at the published lengths. Its printed prefill and decode are the published tok/s measurement. A coding-agent line is not that measurement. A 32768 line is not a research row.

```text
uv run python -m harness.synthetic --model <pipeline> --thinking off
```

The published lengths are temperature 0, decode filled to 128, and prompts of 512, 1024, 4096, and 10000.

## 4. Commit

Once the coding agent passes and the synthetic agent has printed its rates, commit the related code on the current branch, including `main`.

Related code is this iteration's write set: the pipeline entry, package, `docs/<pipeline>/`, and tests that import only this package. A kept probe records its printed rate through the research-claims skill. A fraction of the kernel ceiling does not decide that record.

Leave models, artifacts, the machine lock, and other pipelines out of the commit. Use a Conventional Commit. Do not push.

A failed pipeline smoke, a failed coding agent, or a failed synthetic run is not a commit.

## 5. Compare

The optimization target is decode at 32768 prompt tokens. Utilization is the median from section 3. Compare prefill, decode, and that median with the last kept probe. The attempt is kept when that median is higher and prefill tok/s or decode tok/s is faster. A fraction of the kernel ceiling does not end the attempt or the loop. Use the ceiling row nearest 32768 when the file has one, as a design bound only. Do not invent a 32768 kernel time. Prefill is that probe's prefill tok/s. Decode is that probe's decode tok/s. The published four-length rate does not replace this test. Do not run the file agent, and do not compare a file-agent rate or a coding-agent rate.

If the probe does not keep the change, modify again and run section 3. Reuse the saved ceiling unless a designed kernel changed. Each synthetic run is a new measurement. Commit when the coding agent passes and that synthetic run prints its rates, then start the next attempt. Report the last kept prefill, decode, and utilization. Do not write that rate into another pipeline's note.
