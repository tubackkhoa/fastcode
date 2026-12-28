# DFlash2 instead of the MTP head

- **Cue:** a causal DFlash2 draft exists for this model (RadixArk/Qwen4-35B-A3B-Dflash2 @ 162f0a55); other servers report large gains on code.
- **Tried:** loading it: causal block mask, 16 / 2 heads in the 32 / 8 layout, and the next layer's mix as its input (about 110 lines, dropped; `ni_run --dflash` ran it).
- **Evidence:** real model, greedy, 200 tokens, idle GPU, one run each (code twice). tok/s, MTP 3 drafts / DFlash2 7 drafts / DFlash2 3 drafts: code 53.0, 54.0 / 41.1 / 46.5; tool 62.0 / 38.9 / 46.3; prose 58.2 / 45.2 / 51.8; rewrite 75.1 / 94.6 / 78.4. The same ids in every arm. Tokens per cycle at 7 drafts: 2.73 / 2.58 / 3.02 / 6.63. The streams' mean as input instead of the mix: 2.12 on code.
- **Why:** a cycle is 66 ms with 8 rows against 46 ms with 4, so it needs about 3.6 tokens per cycle on code to break even.
- **Verdict:** rejected. The rewrite gain is what the server's copy lane already gives (ni_run has none).
- **Lesson:** a published study of this same draft had it at 4-8% for one request against 28-33% for MTP. Search earlier notes before building.
