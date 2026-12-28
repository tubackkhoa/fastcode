# FlashAttention and KV compression for decode

- **Cue:** "decode is bound by memory bandwidth".
- **Evidence:** counted from the pack, a 4-row verify reads 2.4 GB of dense weights and 1.5-2.3 GB of experts, against 0.04-0.17 GB of KV: the indexer keeps at most 2,048 positions. Attention was about 5% (short) and 10% (8.5K) of GPU time on a 4-layer copy.
- **Verdict:** rejected without building. SealKV (arXiv 2612.02036) is also lossy, and 0.68x at batch 1 on an H100.
- **Lesson:** count the bytes per part before choosing a bandwidth technique.
