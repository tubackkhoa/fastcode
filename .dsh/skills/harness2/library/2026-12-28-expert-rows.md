# Sharing expert reads between a verify's rows

- **Cue:** 31-37% of the expert reads in a 4-row verify are repeats.
- **Tried:** (1) threadgroups ordered so rows with the same expert are adjacent; (2) each distinct expert's weights loaded once for all its rows; (3) the shared expert on the router's 8-row GEMM.
- **Evidence:** (1) best cycle 44.64 -> 43.95 ms, at most 1.5%; (2) 47.8 -> 55.7 ms and other ids; (3) -0.8% of a 4-layer verify, other rounding.
- **Verdict:** rejected, all three.
- **Lesson:** repeated reads are not a saving by themselves; the grouping cost more than the reads.
