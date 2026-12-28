# Library: what was tried, and what it did

All on Qwen4-35B-A3B 4-bit, M1 Pro (16 GPU cores, 32 GB), macOS 26.3.1, base 93ceb801. Check a number again before using it elsewhere.

| Entry | Cue | Verdict |
|---|---|---|
| [fold small steps into X8 tables](2026-12-28-x8-folds.md) | many short dispatches between GEMMs | ADOPTED, -1.2% verify, bit-exact |
| [4-bit draft head](2026-12-28-draft-q4.md) | drafts read an 8-bit output layer | ADOPTED, -14% draft time |
| [expert reads shared between rows](2026-12-28-expert-rows.md) | rows of a verify pick the same experts | REJECTED, none to 8 ms slower |
| [draft depth by confidence](2026-12-28-draft-depth.md) | late drafts are often wrong | REJECTED (KEEP_BASE), +-2% |
| [DFlash2 instead of MTP](2026-12-28-dflash2-draft.md) | a published block draft for this model | REJECTED, 11-37% slower except on rewrites |
| [FlashAttention, KV compression](2026-12-28-kv-bandwidth.md) | decode is bandwidth-bound | REJECTED, KV is 1-4% of the reads |
