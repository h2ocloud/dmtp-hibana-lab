#!/usr/bin/env python3
"""C3 (no speculation) against itself under other execution shapes (DECISIONS-P3 3): one request in flight vs two vs four
(max-batch 8), per profile; plus the same shape across server restarts (W1's C3 run, when given). Token-id comparison.
  python3 shape_compare.py RESULTS_DIR [W1_RESULTS_DIR]
Prints one table: pairs compared, identical outputs, the first-divergence index of the others (median / min), and how many diverge at index <= 1."""
import glob, json, os, statistics, sys

def load(p):
    return {(r["rep"], r["id"]): r["token_ids"] for r in json.load(open(p))["runs"]} if os.path.exists(p) else None

def first_div(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return i
    return None if len(a) == len(b) else min(len(a), len(b))

def compare(name, A, B, same_rep=False):
    pairs = [(A[k], B[k if not same_rep else k]) for k in sorted(A) if k in B]
    divs = [first_div(a, b) for a, b in pairs]; ds = [d for d in divs if d is not None]
    return f"| {name} | {len(pairs)} | {len(pairs) - len(ds)} | {statistics.median(ds) if ds else '-'} | {min(ds) if ds else '-'} | {sum(1 for d in ds if d <= 1)} |"

print("| comparison | pairs | identical | first divergence median | min | divergence at index <= 1 |"); print("|---|---|---|---|---|---|")
root = sys.argv[1]; w1 = sys.argv[2] if len(sys.argv) > 2 else None
for prof in ("exact", "fast"):
    cells = sorted(glob.glob(os.path.join(root, prof, "C3shape*")))
    if not cells: continue
    d = cells[0]
    c1, c2, c4 = (load(os.path.join(d, f"l2_conc{n}.json")) for n in (1, 2, 4))
    if c1 and c4:
        r0 = {k: v for k, v in c4.items() if k[0] == 0}; r1 = {k: v for k, v in c4.items() if k[0] == 1}
        c1r0 = {k: v for k, v in c1.items() if k[0] == 0}
        print(compare(f"{prof}: 1 in flight vs 4 in flight (rep 0)", c1r0, r0))
        print(compare(f"{prof}: 4 in flight, rep 0 vs rep 1 (repeatability)", r0, r1))
    if c1 and c2:
        print(compare(f"{prof}: 1 in flight vs 2 in flight", {k: v for k, v in c1.items() if k[0] == 0}, {k: v for k, v in c2.items() if k[0] == 0}))
    if c1:
        print(compare(f"{prof}: 1 in flight, rep 0 vs rep 1 (repeatability)", {k: v for k, v in c1.items() if k[0] == 0}, {k: v for k, v in c1.items() if k[0] == 1}) if any(k[0] == 1 for k in c1) else f"| {prof}: 1 in flight repeat | - | - | - | - | (one rep only) |")
    if c1 and w1:
        old = load(os.path.join(w1, prof, "C3", "l2.json"))
        if old: print(compare(f"{prof}: this run vs W1 C3 (after a server restart), 1 in flight", {k: v for k, v in c1.items() if k[0] == 0}, {k: v for k, v in old.items() if k[0] == 0}))
