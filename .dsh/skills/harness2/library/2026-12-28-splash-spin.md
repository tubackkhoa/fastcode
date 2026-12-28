# The GPU spins through an expert handshake (from Splash)

- **Cue:** with streamed experts every layer waits for the CPU once, 40 a cycle; the notes had 8 ms a cycle of handshakes.
- **Tried:** decode and verify hand the ids over through shared memory (system memory scope) and spin; the event wait stays behind the spin and decides. After `host_step_wait` in Splash 1.9.3 (runtime/metal/kernels/host_step.metal; about 100 lines, dropped).
- **Evidence:** standalone, us per handshake: event 175-186, with the heater 186, spin + event wait 65-88, spin alone 3-9. Real model, 160 tokens, against the heater: 75% of the experts in memory, 3 rounds, code 29.5 -> 31.4, prose 37.3 -> 38.2 tok/s; 50%, 2 rounds, code 23.9 -> 24.8. Spin and heater together: +1.7%. The same ids; 392 logit rows bitwise identical at 50%.
- **Verdict:** works, not kept: it helps only with streamed experts (`--experts`), and nothing with every expert in memory, the usual setup here. Worth redoing if streaming becomes the usual setup.
- **Not taken:** the spin alone (a read longer than the spin would give wrong output); an event signal followed by a spin (the CPU did not see the signal in time); Splash's draft layers run ahead between cycles (the GPU idles 0.8 of 49.5 ms, so under 1.6%); its reduced draft vocabulary (we have one); two chains side by side (its authors say Qwen4 loses by it).
- **Lesson:** compare with what the user already runs (here the heater), not with the plain default.
