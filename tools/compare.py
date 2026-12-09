#!/usr/bin/env python3
"""python3 compare.py raw REF_CFG CFG [CFG ...]   -> speed table (median over non-warm-up passes) + greedy-output identity vs REF_CFG.
Identity = same out_sha256 for the same prompt id at c1 (pass 1..n). First divergence position is printed for mismatches."""
import json, sys, glob, statistics, os
raw, ref, cfgs = sys.argv[1], sys.argv[2], sys.argv[3:]
def load(cfg, conc):
    rows = []
    for f in sorted(glob.glob(f"{raw}/{cfg}/c{conc}_pass*.json")):
        d = json.load(open(f)); 
        if d["warmup"]: continue
        rows.append(d)
    return rows
def med(x): x = [v for v in x if v is not None]; return statistics.median(x) if x else None
print(f"{'cfg':22s} " + " ".join(f"c{c}:agg_tps  per_user  accept  tok/round" for c in (1, 4, 8)))
for cfg in [ref] + cfgs:
    cells = []
    for c in (1, 4, 8):
        ps = load(cfg, c)
        cells.append("%9s %8s %7s %8s" % tuple("-" if v is None else f"{v:.2f}" for v in (
            med([p["agg_tps"] for p in ps]), med([med([r.get("decode_tps") for r in p["results"]]) for p in ps]),
            med([p["acceptance"] for p in ps]), med([p["tokens_per_round"] for p in ps]))))
    print(f"{cfg:22s} " + " | ".join(cells))
print("\nGreedy identity vs", ref, "(c1)")
refp = load(ref, 1)
if refp:
    refmap = {r["id"]: r for r in refp[0]["results"]}
    for cfg in cfgs:
        ps = load(cfg, 1); 
        if not ps: continue
        same = diff = 0; bad = []
        for r in ps[0]["results"]:
            q = refmap.get(r["id"])
            if q is None or "error" in r or "error" in q: continue
            if r["out_sha256"] == q["out_sha256"]: same += 1
            else:
                diff += 1; a, b = r["text"], q["text"]; i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
                bad.append((r["id"], i, len(a), len(b)))
        print(f"{cfg}: identical {same}/{same+diff}; mismatches (id, first differing char, len, ref_len): {bad}")
