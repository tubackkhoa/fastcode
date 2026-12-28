---
name: harness2
description: Make this engine faster with the Harness² loop (Propose, Probe, Compose, Reflect; arXiv 2610.14224). Use when asked to optimize inference speed, tok/s, a Metal kernel, drafting or the verify cycle, or to "use Harness²" here.
---

# harness2: Propose, Probe, Compose, Reflect on an inference engine

Claude runs this loop itself. The `harness2` command (github.com/google-research/harness2) is not called: it edits an
agent's prompts and scores three built-in benchmarks through paid model APIs, and has no adapter for a native engine.
What is taken from it is the method:

| Harness² | Here |
|---|---|
| harness being edited | kernels, dispatch plans, drafting policy, their defaults |
| executor | `ni_run` on the real model, through `scripts/probe.py` |
| INV candidate (how the agent works) | the same outputs with less work: kernels, tiling, barriers, syncs |
| DOM candidate (what a practitioner knows) | what coding text allows: draft depth, copying, acceptance |
| behavioral contrast | the same prompts, alternated builds: tok/s, tokens per cycle, ms per cycle, the ids |
| library of adopted harnesses | `library/`, one file per experiment |

Unlike the paper's setting there is a verifier here (the ids and the logits), so it decides, not judgment.

## The loop

1. **Read `library/INDEX.md`.** An entry's numbers are a hypothesis on another Mac, model or commit; check them again.
2. **Reference.** Freeze the current build outside `build/` (`cp build/ni_run build/logit_dump DIR/`). Run it twice,
   then `NI_PROFILE=1` for the kernels and `NI_SPEC_SPLIT=1` for drafts against verify.
3. **Propose** one INV and one DOM candidate, each tied to a number in the profile, with the gain it could give at best.
   Drop it if that ceiling is under 2%.
4. **Validate before any model run.** It builds; a new kernel runs small with `MTL_SHADER_VALIDATION=1
   MTL_DEBUG_LAYER=1`; a kernel meant to be exact is compared bit for bit in a microbenchmark.
5. **Probe** each candidate alone: `python3 scripts/probe.py MODEL "base||DIR/ni_run" "new|ENV=V|build/ni_run"`.
6. **Compose.** Merge, revise, take one, or KEEP_BASE. KEEP_BASE is a real answer. Probe the merged build again: gains
   do not add up by themselves.
7. **Gate** what is kept with AGENTS.md's output check (`logit_dump`, `tools/logit_compare.py`) and CPU tests.
8. **Reflect.** Add `library/<date>-<name>.md` with cue, change, evidence, verdict and lesson, and a line in the index.
   Rejected candidates get an entry too. No evidence, no lesson.

## Rules

- One model at a time, under the GPU lock (`probe.py` takes it).
- A run that swapped is not evidence; `probe.py` marks it.
- One good run is weak evidence. Report every run, and the prompts that got slower.
- Repo rules win over this file: defaults, setups, PR content and commits are in AGENTS.md.

## Measuring when the Mac is not quiet

- `scripts/quiet.sh` waits for an idle GPU; the GPU lock does not cover other programs.
- For gains under 3%, `scripts/ni_run_probe.patch` alternates a switch cycle by cycle in one process (it needs a
  `g_probe` global that the code under test reads). Compare low percentiles, and run A/A first. Never commit it.
- A copy of the model cut to 4 or 10 layers (a changed config, symlinked weights) fits when the full one swaps, and runs
  under shader validation. It times kernels only; its text means nothing.
- Finish on the real model through `tools/dora_chat.py --model qwen4`, `DORA_BIN` choosing the build: that is what the
  user sees.
