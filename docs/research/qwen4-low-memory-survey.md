# Qwen4-35B-A3B in less memory: the survey behind the work

A survey from December 2026, made before 4-bit expert streaming was built and updated once after it. For what the
engine does now, its measured speeds and how to use it, read [Running Qwen4-35B-A3B in less
memory](../qwen4-low-memory.md). This page keeps the wider list of options, their sources, and a design that is not
built.

Unless a line says "measured here" (one M1 Pro, 16 GPU cores, 32 GB, macOS 26.3.1), numbers are the cited authors' own,
often on another model, engine or Mac, and were not reproduced. The weights stay at 4 bits throughout.

## How the estimates held up

| Experts in memory | Estimated memory | Measured here | Estimated new code | Measured here |
|---|---:|---:|---:|---:|
| 50% | 13.8 GB | 14 GB | 20-35 tok/s | 31 tok/s |
| 25% | 9.3 GB | 9.5 GB | 6-25 tok/s | 18 tok/s |

The estimates came from the size of each part, published miss rates for a sibling model with the same expert size
([arXiv 2610.34721](https://arxiv.org/pdf/2610.34721)) and SSD read times on other Macs. The measured speeds are one run
each.

## The options

| Option | Memory | Cost | State |
|---|---|---|---|
| N-gram table left on the SSD | 12.80 GB never loaded | 0-8% slower decode in another engine | On |
| Vision tower loaded on the first image | 0.89 GB | none for text | On |
| Experts streamed from the SSD | about 9 GB less at 50% | 54 to 31 tok/s (measured here) | Built, chosen by hand |
| One slot, smaller prefill chunk | 0.22 GB per slot, up to about 0.8 GB for the chunk | slower prompts, not measured | Exists |
| 8-bit KV rows | 0.17 GB at 16K tokens, 0.69 GB at 64K | moves outputs; not measured on this model | Exists |
| Embedding read from its file | 0.54 GB | none expected | Idea |
| The MTP head's experts in the store | up to 0.45 GB | not measured | Idea |
| Less tool output in the context | 0.4-1.05 GB at 64K, estimated | depends on the agent | Outside the engine |
| KV rows read from the SSD when the sparse indexer picks them | up to about 1.3 GB at 64K, estimated | not measured | Idea |

**N-gram table.** In another engine on an M5 Pro, moving the table to the SSD took memory from 34.7 to 22.6 GB, and
decode from 101-106 to 93-97 tok/s, with the same answers
([vogella](https://vogella.com/blog/using-and-optimizing-qwen4-35b-a3b/)). One refinement is open: a row's codes, scales
and biases are in three tensors, so a cold token can touch 48 pages to read 1,280 bytes. Storing them together would make
that 16.

**KV cache.** At 8 bits, a llama.cpp run on a sibling model found KL 0.0016 and 98.6% top-1 agreement
([write-up](https://dev.to/defilan/turboquant-on-a-macbook-pro-part-2-perplexity-kl-divergence-and-asymmetric-kv-on-m5-max-1gb1)).
At 4 bits, a sibling model kept 53% of its agent trajectories
([llama.cpp #21385](https://github.com/ggml-org/llama.cpp/issues/21385)). Dropping rows is risky for code: with a
2,048-token budget on long coding sessions, two known methods passed 3% and 42% of hidden tests, though the paper's own
method passed 97% ([arXiv 2611.10240](https://arxiv.org/abs/2611.10240)).

**Recurrent state.** Not worth compressing. It is 67 MB a copy, and a simple 8-bit version on similar models took GSM8K
from 0.600 to 0.345. The same paper avoids that loss by carrying the rounding error forward
([arXiv 2611.38968](https://arxiv.org/abs/2611.38968)).

**Shorter context.** Pruning tool output removed 23-54% of tokens on SWE-bench Verified without losing success
([SWE-Pruner](https://arxiv.org/abs/2601.16746)), and trimming agent histories removed 40-60%
([AgentDiet](https://arxiv.org/html/2509.23586v2)). Neither used a small local model. Here it has to happen before the
text first enters the context: the recurrent state cannot be rewound, so changing an earlier turn means reading the
prompt again from the nearest restore point.

## Ideas the evidence speaks against

- **Mapping the expert file as one Metal buffer.** On an M4 Max, macOS kept 8-10 GiB in memory for 2 GiB used
  ([DS4 #638](https://github.com/antirez/ds4/issues/638)).
- **Letting page faults load experts.** On an M2 Air, a 3.2 MiB expert took 9.88 ms by page fault and 2.79 ms by `pread`
  ([TurboFieldfare](https://raw.githubusercontent.com/drumih/turbo-fieldfare/main/docs/OPTIMIZATION_JOURNEY.md)).
- **Compressing cold experts, or storing experts used together side by side.** LZ4 lost 13% and the new order gained
  nothing on an M3 Max ([flash-moe](https://github.com/danveloper/flash-moe)).
- **Leaving experts out.** On Qwen3-30B-A3B, quality holds with 30% removed and collapses beyond 50%
  ([LightMoE](https://aclanthology.org/2026.findings-acl.1062.pdf)). Removing three particular experts out of 6,144 took
  average accuracy from 70.2 to 55.0 ([Super Experts](https://arxiv.org/html/2507.23279v3)).

The survey also suggested predicting experts further ahead, reading through macOS's file cache and repacking the
experts. What our own tests found is in [What did not make it
faster](../qwen4-low-memory.md#what-did-not-make-it-faster).

## Not built: a store that follows free memory

Today the share of experts in memory is fixed when the model loads. The design would let it change while running:

1. **With memory free,** every expert is in memory, the GPU never waits for the CPU, and speed is about that of the pack
   loaded whole.
2. **Under memory pressure,** the store gives back its least useful experts, a chunk at a time, instead of letting macOS
   swap them. Experts can always be read again from the pack, so nothing is written to the SSD.
3. **When pressure clears,** it reads them back in the background, most used first, from a small list kept on the Mac.

Outputs should not depend on how full the store is, so draft depth and kernels would have to stay the same at every size.

What could go wrong:

- **Large stores may stall on some Macs.** An M4 Pro on macOS 27 took 0.5-3 s longer per command buffer once GPU memory
  passed about 45% of RAM with a partial store, so the engine's automatic sizing stays under 40% before the M5. The 75%
  run here used 18 of 32 GB at 38 tok/s, too fast for such a stall. That is one Mac and one macOS version.
- **Short prompts.** A chunk of 64 rows or more uses nearly every expert, so even a short prompt can read most of the
  missing ones.
- **Shrinking and growing during a reply** needs its own tests for speed and identical outputs.

## Faster, but with different outputs

Giving experts already in memory a small advantage in the router cut reads at 25% from 54 to 8-17 per token on a sibling
model, at KL 0.03-0.05 ([arXiv 2610.34721](https://arxiv.org/pdf/2610.34721)). Under this project's rules that could only
be part of the `fast` [profile](../profiles.md), after its own output check.
