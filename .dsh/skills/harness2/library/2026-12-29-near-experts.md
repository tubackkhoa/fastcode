# Prefer experts already in memory (from LocalMaxxer)

- **Cue:** at 50% of the experts a cycle spends about 30 ms waiting for the SSD.
- **Tried:** `NI_STORE_NEAR=0.2`: the router's best 5 of 8 stay, the last 3 are picked with 0.2 of the score range added to experts that have a slot; the next layer's read-ahead uses the same rule. LocalMaxxer's `route_biased`; its Mac speed table was not reproduced.
- **Evidence:** off -> on, tok/s, 2 alternated rounds, heater on in both. 75%: code 27.6 -> 30.4, prose 33.0 -> 38.0; 50%: 22.2 -> 26.4, 27.1 -> 32.2; 25%: 12.2 -> 18.5, 13.9 -> 21.8. ms per cycle fall as much (50%: 88 -> 74), so it is not the changed text. At 50% the SSD reads halve (20.6 -> 10.4 GB in 159 tokens).
- **Outputs:** off, and on with a bias near 0: 392 rows bitwise identical to every expert in memory. On, 768 positions: top-1 97.9 / 97.5 / 97.3% and mean KL 0.007 / 0.009 / 0.017 at 75 / 50 / 25%, next-token loss not worse. GSM8K first 80: exact 79, 50% 79 (the same miss), 25% 78. Not repeatable at temperature 0.
- **Settings:** bias 0.1 and 0.5 are about as fast; keeping 6 is slower; keeping 3 cuts the cycle by another 5% for KL 0.015 at 50%.
- **Verdict:** kept as an option (`--fast-experts`), off by default because it changes the outputs. It does nothing with every expert in memory, which stays the fastest setup.
