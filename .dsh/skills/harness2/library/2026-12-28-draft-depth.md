# Draft depth chosen by confidence

- **Cue:** tokens per cycle vary a lot by prompt (2.3 on new code, 3.8 on a rewrite).
- **Evidence:** fixed depth on new code: 1 / 2 / 3 / 5 / 7 drafts give 44.1 / 49.3 / 49.5 / 42.2 / 34.9 tok/s. A confidence cut-off, simulated on held-out prompts: +1-2% code, ~0 tool calls, -2% prose.
- **Verdict:** KEEP_BASE. Depth 3 is the flat top, and the copy lane already covers rewrites.
- **Lesson:** simulate a policy from logged cycles before writing it.
