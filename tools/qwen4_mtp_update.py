#!/usr/bin/env python3
"""A Qwen4-35B-A3B pack with Qwen's updated MTP head ("Update MTP weights (1207)", 7-8 Dec 2026).

  python3 tools/qwen4_mtp_update.py PACK_DIR OUT_DIR [--rev REVISION]

Packs made before that update carry the first head, which drafts worse. This reads the head's 31 tensors from Qwen's
checkpoint by range (about 3.8 GB), quantizes them as the 4-bit pack has them (experts 4-bit group 64, the other
matrices 8-bit group 64) and writes OUT_DIR: mtp.safetensors, and links to every other file of PACK_DIR, which must stay.
The head only proposes tokens; the replies are the target's. On the revision before the update (849378c8) the dense
tensors come out bit for bit as the pack's own.
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4_exp_pack as P  # noqa: E402

REPO, REV = "Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def head(rev):
    src, items = P.Remote(REPO, rev), []

    def add(mod, a, bits):
        w, s, b = P.quantize(a, bits, 64)
        items.extend([(mod + ".weight", w, "U32"), (mod + ".scales", s, "BF16"), (mod + ".biases", b, "BF16")])

    names = sorted(k for k in src.index if k.startswith("mtp."))
    if len(names) != 31:
        raise SystemExit(f"{REPO}@{rev}: {len(names)} MTP tensors, 31 expected")
    with ThreadPoolExecutor(8) as pool:
        for n in names:
            a = src.fetch([n], pool)[n]
            if n.endswith("experts.gate_up_proj"):  # gate and up, stacked along the rows
                half = a.shape[1] // 2
                add("mtp.layers.0.mlp.switch_mlp.gate_proj", a[:, :half], 4)
                add("mtp.layers.0.mlp.switch_mlp.up_proj", a[:, half:], 4)
            elif n.endswith("experts.down_proj"):
                add("mtp.layers.0.mlp.switch_mlp.down_proj", a, 4)
            elif a.ndim >= 2 and "block_inject" not in n:
                add(n[: -len(".weight")], a, 8)
            else:
                items.append((n, np.asarray(a), "BF16"))
            P.log(n)
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    ap.add_argument("out")
    ap.add_argument("--rev", default=REV)
    a = ap.parse_args()
    pack, out = os.path.abspath(os.path.expanduser(a.pack)), os.path.abspath(os.path.expanduser(a.out))
    if not os.path.exists(os.path.join(pack, "mtp.safetensors")):
        raise SystemExit(f"{pack}: no mtp.safetensors")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    items = head(a.rev)
    os.makedirs(out)
    for f in os.listdir(pack):
        if f != "mtp.safetensors" and not f.startswith("."):
            os.symlink(os.path.join(pack, f), os.path.join(out, f))
    w = P.SafetensorsWriter(os.path.join(out, "mtp.safetensors"), [(n, d, list(x.shape)) for n, x, d in items],
                            metadata={"format": "mlx"})
    for n, x, _ in items:
        w.write(n, x)
    P.log(f"wrote {out}")


if __name__ == "__main__":
    main()
