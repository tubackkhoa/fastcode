#!/usr/bin/env python3
"""Interleaved A/B of engine settings on the English prompts, with a check that every arm writes the same tokens.

  python3 tools/dora_ab.py MODEL_DIR "base|" "chain|NI_KFLASH=0" ["other build||path/to/ni_run"]

An arm is "name|ENV=V ENV=V|binary". Prints each arm's harmonic mean tok/s, tokens per cycle, GPU ms per cycle, the
draft pass's share of it, and how many replies match the first arm's token for token. Replies are greedy.
"""
import argparse
import os
import re
import statistics as st
import subprocess
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(binary, env, model, ids, tokens):
    command = [binary, model, ids, str(tokens), "0", "--dflash", "auto", "--ignore-eos"]
    p = subprocess.run(command, cwd=ROOT, env={**os.environ, **env}, capture_output=True, text=True)
    out = p.stdout + p.stderr

    def number(pattern):
        m = re.search(pattern, out)
        return float(m[1]) if m else 0.0

    tps = number(r"decode.*?\(([\d.]+) tok/s\)")
    ids = re.search(r"^ids: (.*)", out, re.M)
    if not tps or not ids:
        raise SystemExit(f"ni_run failed:\n{out[-800:]}")
    return dict(tps=tps, tpc=number(r"([\d.]+) tok/cycle"), gpu=number(r"([\d.]+) ms GPU/cycle"),
                draft=number(r"GPU ms/cycle mean ([\d.]+)"), ids=ids[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--prompts", default=os.path.join(ROOT, "bench/prompts/dora_en7.txt"), help="lines of: name ids")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=256)
    a = ap.parse_args()
    prompts = [line.split() for line in open(a.prompts)]
    arms = []
    for spec in a.arms:
        name, env, binary = (spec.split("|") + ["", ""])[:3]
        arms.append((name, dict(x.split("=", 1) for x in env.split()), binary or os.path.join(ROOT, "build/ni_run")))
    results = defaultdict(dict)
    for r in range(a.rounds):
        for prompt, ids in prompts:
            for name, env, binary in arms if r % 2 == 0 else arms[::-1]:
                results[name][prompt, r] = run(binary, env, os.path.expanduser(a.model), ids, a.tokens)
    base = results[arms[0][0]]
    base_mean = st.harmonic_mean([x["tps"] for x in base.values()])
    print(f'{"arm":14}{"tok/s":>7}{"vs first":>9}{"tok/cycle":>10}{"ms/cycle":>9}{"draft ms":>9}{"same text":>10}  per prompt')
    for name, _, _ in arms:
        rows = results[name]
        mean = st.harmonic_mean([x["tps"] for x in rows.values()])
        same = sum(x["ids"] == base[key]["ids"] for key, x in rows.items())
        each = " ".join(f'{p}:{st.mean(x["tps"] for (q, _), x in rows.items() if q == p):.0f}' for p, _ in prompts)
        tpc, gpu, draft = (st.mean(x[k] for x in rows.values()) for k in ("tpc", "gpu", "draft"))
        print(f"{name:14}{mean:7.1f}{(mean / base_mean - 1) * 100:+8.1f}%{tpc:10.2f}{gpu:9.2f}{draft:9.2f}"
              f"{same:7}/{len(rows)}  {each}")


if __name__ == "__main__":
    main()
