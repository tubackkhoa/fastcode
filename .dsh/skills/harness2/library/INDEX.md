# Library: what was tried, and what it did

All on Qwen4-35B-A3B 4-bit, M1 Pro (16 GPU cores, 32 GB), macOS 26.3.1, base 93ceb801. Check a number again before using it elsewhere.

| Entry | Cue | Verdict |
|---|---|---|
| [fold small steps into X8 tables](2026-12-28-x8-folds.md) | many short dispatches between GEMMs | ADOPTED, -1.2% verify, bit-exact |
| [4-bit draft head](2026-12-28-draft-q4.md) | drafts read an 8-bit output layer | ADOPTED, -14% draft time |
| [expert reads shared between rows](2026-12-28-expert-rows.md) | rows of a verify pick the same experts | REJECTED, none to 8 ms slower |
| [draft depth by confidence](2026-12-28-draft-depth.md) | late drafts are often wrong | REJECTED (KEEP_BASE), +-2% |
| [DFlash2 instead of MTP](2026-12-28-dflash2-draft.md) | a published block draft for this model | REJECTED, 11-37% slower except on rewrites |
| [the GPU spins through an expert handshake](2026-12-28-splash-spin.md) | experts streamed: 40 CPU waits a cycle | NOT KEPT, +2-6% while streaming, 0 otherwise |
| [prefer experts already in memory](2026-12-29-near-experts.md) | experts streamed: SSD waits are a third of a cycle | OPTION, off by default: +10-15% at 75%, +19% at 50%, +50% at 25%, other outputs |
| [the remaining 8-bit layers at 4 bits](2026-12-28-dense4.md) | dense weights are half the reads | REJECTED, -2 to -5% a cycle, other outputs |
| [FlashAttention, KV compression](2026-12-28-kv-bandwidth.md) | decode is bandwidth-bound | REJECTED, KV is 1-4% of the reads |
