#!/usr/bin/env python3
"""Alternated A/B of ni_run builds or settings on coding prompts (MTP drafting, temperature 0).

  python3 probe.py MODEL "base||/tmp/ref/ni_run" "new|NI_X=1|build/ni_run" [--prompts code,tool] [--rounds 2]

An arm is "name|ENV=V ENV=V|binary". Order is A B, B A, ... Prints every run, then per arm and prompt the median tok/s
and the ids against the first arm. A run during which macOS read back swapped pages is marked "swap".
"""
import argparse
import os
import re
import statistics as st
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def swapins():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return int(re.search(r"Swapins:\s+(\d+)", out)[1])


def run(binary, env, model, ids, tokens, spec):
    lock = os.environ.get("BENCH_GPU_LOCK", "/tmp/kapitsa-gpu.lock")
    cmd = ["lockf", "-k", "-t", "600000", lock, binary, model, ids, str(tokens), "0", "--spec", str(spec), "--ignore-eos"]
    before = swapins()
    p = subprocess.run(cmd, env={**os.environ, "NI_LOCK_HELD": "1", **env}, capture_output=True, text=True)
    m = re.search(r"spec decode.*?\(([\d.]+) tok/s\).*?([\d.]+) tok/cycle.*?([\d.]+) ms wall/cycle", p.stderr)
    out = re.search(r"^ids: (.*)", p.stdout, re.M)
    if p.returncode or not m or not out:
        raise SystemExit(f"{binary} failed ({p.returncode}):\n{p.stderr[-1500:]}")
    return dict(tps=float(m[1]), tpc=float(m[2]), wall=float(m[3]), ids=out[1].split(), swap=swapins() - before)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--file", default=HERE.parent / "prompts/coding4.txt", help="lines of: name ids")
    ap.add_argument("--prompts", default="code,tool")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--spec", type=int, default=3)
    ap.add_argument("--max-swap", type=int, default=4000, help="pages read back from swap before a run is marked")
    a = ap.parse_args()
    ids = dict(line.split() for line in open(a.file))
    arms = []
    for spec in a.arms:
        name, env, binary = (spec.split("|") + ["", ""])[:3]
        arms.append((name, dict(x.split("=", 1) for x in env.split()), binary or "build/ni_run"))
    names, model = a.prompts.split(","), os.path.expanduser(a.model)
    rows = {}
    for r in range(a.rounds):
        for q in names:
            for name, env, binary in arms if r % 2 == 0 else arms[::-1]:
                x = rows[name, q, r] = run(binary, env, model, ids[q], a.tokens, a.spec)
                print(f"{q:8} r{r} {name:10} {x['tps']:6.1f} tok/s {x['tpc']:5.2f} tok/cycle {x['wall']:6.2f} ms/cycle"
                      f"{'  swap ' + str(x['swap']) if x['swap'] > a.max_swap else ''}", flush=True)
    print()
    for q in names:
        base = st.median(rows[arms[0][0], q, r]["tps"] for r in range(a.rounds))
        first = rows[arms[0][0], q, 0]["ids"]
        for name, _, _ in arms:
            med = st.median(rows[name, q, r]["tps"] for r in range(a.rounds))
            got = [rows[name, q, r]["ids"] for r in range(a.rounds)]
            diff = [next((i for i, (x, y) in enumerate(zip(first, g)) if x != y), None) for g in got]
            same = "same ids" if all(d is None for d in diff) else f"ids differ from token {min(d for d in diff if d is not None)}"
            print(f"{q:8} {name:10} {med:6.1f} tok/s {(med / base - 1) * 100:+6.1f}%  {same}")


if __name__ == "__main__":
    main()
