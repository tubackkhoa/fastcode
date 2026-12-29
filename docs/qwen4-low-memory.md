# Running Qwen4-35B-A3B in less memory

The 4-bit pack takes about 21 GB with every expert in memory. Keeping half of the experts in memory and reading the
rest from the SSD takes 14 GB and gives the same outputs, at 31 instead of 54 tok/s for new code on an M1 Pro. This page
says where the memory goes, what streaming costs, what did not make it faster, and what is left to try.

**Measured here** means on one Mac: M1 Pro (16 GPU cores, 32 GB), macOS 26.3.1, December 2026. Results from other
engines, Macs or models are cited from their authors; none of them were reproduced here. Sizes in the first section are
in GB of 10^9 bytes.

## Where the memory goes

The pack holds 35.33 GB of tensors and the engine loads 21.64 GB of them (from the file headers and the loader).

| Component | GB | In memory | What one token uses |
|---|---:|---|---|
| Routed experts, 40 layers x 256, 4-bit | 18.12 | yes, or a share of them | 320 experts, 0.57 GB |
| DeltaNet mixers, attention, hyper-connections, shared experts, routers | 1.93 | yes | all |
| LM head, 8-bit | 0.54 | yes | all |
| Token embedding, 8-bit | 0.54 | yes | one row |
| MTP drafting head | 0.51 | yes | 8 of its 256 experts per draft step |
| N-gram table | 12.80 | no, mapped from the SSD | 16 rows, 1,280 bytes |
| Vision tower | 0.89 | no, loaded on the first image | nothing for text |

On top come the prefill buffers (about 1.1 GB at 2,048 rows, calculated), 0.22 GB of recurrent state per slot, and the
KV cache: 26,752 bytes per token, so 0.44 GB at 16K tokens and 1.75 GB at 64K.

Experts are 84% of what is loaded and a token reads 3% of them. Nothing else is worth more than about a gigabyte.

## Streaming the experts

```bash
python3 tools/dora_chat.py --model qwen4 --experts 50   # or the menu on the chat page
NI_EXPERT_STORE=9.06 build/dora serve --model <folder>  # GB of experts kept in memory
```

The [expert store](../src/model/expert_store.h) keeps the most useful experts in an arena. In each layer the GPU writes
which experts it needs and waits, a CPU thread reads the missing ones from the SSD, and the GPU goes on. Decoding and
draft checking read the arena through a slot table. A prompt chunk copies its experts into one layer's normal layout
(0.45 GB), so the prefill kernels are unchanged. Without the setting the pack loads whole.

Measured here through the server, one run each, with `NI_GPU_HEAT=1` (which `dora_chat.py` sets with `--experts`):

| Experts in memory | Process memory | New code | Rewrite a file | Tool call |
|---|---:|---:|---:|---:|
| All, without the store | 21 GB | 54 tok/s | 104 tok/s | 61 tok/s |
| 75% | 18 GB | 38 tok/s | 66 tok/s | 43 tok/s |
| 50% | 14 GB | 31 tok/s | 43 tok/s | 25 tok/s |
| 25% | 9.5 GB | 18 tok/s | 20 tok/s | 14 tok/s |

- **Outputs:** at 50%, 8 prefill, 192 step and 192 verify rows were bitwise identical to the pack loaded whole.
- **Prompts:** 14,848 tokens took 44.9 s at 50% and 42.2 s with every expert in memory.
- **Elsewhere:** another engine with 25% of this model's experts in memory fell from about 100 to 25-33 tok/s on an
  M5 Pro ([vogella](https://vogella.com/blog/using-and-optimizing-qwen4-35b-a3b/)).

### Preferring experts already in memory (optional, changes the replies)

```bash
python3 tools/dora_chat.py --model qwen4 --experts 50 --fast-experts
NI_EXPERT_STORE=9.06 NI_STORE_NEAR=0.2 build/dora serve --model <folder>
```

Off by default. While decoding and checking drafts, a token's best 5 of 8 experts in each layer stay as the router ranked
them, and the other 3 are picked with a bonus for experts that are in memory. `NI_STORE_NEAR` is the bonus as a share of
the router's score range, `NI_STORE_NEAR_KEEP` (default 5) how many are left alone. Prompts are read exactly, and with
every expert in memory the setting does nothing. The rule is
[LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer)'s; [arXiv 2610.34721](https://arxiv.org/abs/2610.34721) has a
similar one.

M1 Pro 32 GB, macOS 26.3.1, `ni_run` with MTP drafts, 128-160 tokens, two alternated rounds, medians, a desktop in use:

| Experts in memory | New code | Prose | ms per cycle, code | Same top token | Mean KL | GSM8K, first 80 |
|---|---:|---:|---:|---:|---:|---:|
| 75% | 27.6 -> 30.4 tok/s | 33.0 -> 38.0 | 71 -> 66 | 97.9% | 0.007 | not run |
| 50% | 22.2 -> 26.4 tok/s | 27.1 -> 32.2 | 88 -> 74 | 97.5% | 0.009 | 79 |
| 25% | 12.2 -> 18.5 tok/s | 13.9 -> 21.8 | 160 -> 106 | 97.3% | 0.017 | 78 |

- **Outputs:** compared with the exact model over 768 positions; the exact model has 79 of 80 on GSM8K. The loss on the
  real next token did not rise. 10 small coding tasks all passed at 50% and at 25%, which is too easy to show a small loss.
- **Not repeatable:** the picks depend on what is in memory, so a prompt can get another reply at temperature 0.
- **Not tested:** long chats, long documents, agents, other languages, other Macs.

## Where the time goes

A draft cycle of new code at 50%, in milliseconds (measured here; the shares are differences between runs):

| Part | ms |
|---|---:|
| The model itself | 48 |
| Handshakes, with almost no reads (a store 0.1% short of every expert) | 8 |
| Waiting for experts from the SSD | 30 |

The SSD is the limit, not the handshake. Reading one expert (1.77 MB in nine pieces) takes about 0.7 ms and two take
1.0 ms. In recorded runs replayed at 50%, about half of the layers missed at least one expert.

## What did not make it faster

All measured here at 50%, and none of it is in the code:

| Idea | Result |
|---|---|
| Rules based on how often an expert is used | More misses than keeping the most recently used, in replayed runs |
| Predicting 12 or 16 experts of the next layer per row instead of 8 | 27 and 21 tok/s against 32: wrong guesses keep the SSD busy |
| Predicting 3 to 5, and dropping wrong guesses still queued | 33.6-33.8 tok/s against 34.1 over three alternated rounds |
| Reading through macOS's file cache | No gain |
| A page-aligned copy of the experts | About 13% faster reads in a separate test, for 18 GB of disk; not built |

Other engines report two more dead ends. Wrapping a mapped file as one Metal buffer made macOS keep far more of it in
memory than was used ([DS4 #638](https://github.com/antirez/ds4/issues/638)), and compressing cold experts with LZ4 cost
13% ([flash-moe](https://github.com/danveloper/flash-moe)). Leaving rarely used experts out altogether costs accuracy
([LightMoE](https://aclanthology.org/2026.findings-acl.1062.pdf)).

## Smaller savings

| Option | Saves | Status |
|---|---|---|
| `--slots 1` | 0.22 GB per slot | Exists |
| `--prefill-chunk 512` | about 0.8 GB, calculated | Exists; slower prompts, not measured |
| `NI_KV_I8=1`, 8-bit KV | 0.17 GB at 16K, 0.69 GB at 64K | Exists; moves outputs, not measured on this model |
| The embedding read from its file | 0.54 GB | Idea |
| The MTP head's experts in the store | up to 0.45 GB | Idea |

Smaller KV formats are a risk for agents: with 4-bit KV, a sibling model kept 53% of its agent trajectories in one
benchmark ([llama.cpp #21385](https://github.com/ggml-org/llama.cpp/issues/21385)).

## Open questions

- **16 GB Macs are untested.** The memory planner still counts every expert of a 4-bit pack, so it may refuse the model
  or shrink its context there.
- **Streaming does not start by itself** when memory is short; the share is chosen by hand.
- **Working on the experts already in memory while the others load** could save about 6% at 50% (estimate).
- Long prompts through the server and several slots at once have not been measured with the store.

The wider list of options, with sources and a design for a store that follows free memory, is in the
[survey](research/qwen4-low-memory-survey.md).
