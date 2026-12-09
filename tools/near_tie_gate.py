#!/usr/bin/env python3
"""Summarise near_tie.py outputs and apply the gate: exit 3 if any divergence is a 'suspect' (clear margin, cfg token not top-2).
  python3 near_tie_gate.py exact_near_tie.json fast_near_tie.json
Per profile and configuration: divergence points, near-tie count and ratio, suspects, and the token-index-1 subset reported alone."""
import collections, json, sys
rows = [r for p in sys.argv[1:] for r in json.load(open(p))]
agg = collections.defaultdict(collections.Counter)
for r in rows:
    k = (r["profile"], r["cfg"]); agg[k]["n"] += 1; agg[k][r["verdict"]] += 1
    if r["index"] == 1:
        agg[k]["idx1_n"] += 1; agg[k]["idx1_" + r["verdict"]] += 1
    if r["index"] == 0: agg[k]["idx0_n"] += 1
print("| profile | cfg | divergence points | near-tie | suspect | near-tie ratio | token index 1: points | index 1 near-tie | index 0 divergences |")
print("|---|---|---|---|---|---|---|---|---|")
for (prof, cfg), c in sorted(agg.items()):
    print(f"| {prof} | {cfg} | {c['n']} | {c['near-tie']} | {c['suspect']} | {c['near-tie'] / c['n']:.2f} | {c['idx1_n']} | {c['idx1_near-tie']} | {c['idx0_n']} |")
sus = [r for r in rows if r["verdict"] == "suspect"]
for r in sus:
    print("SUSPECT", r["profile"], r["cfg"], r["id"], "index", r["index"], "gap12 %.3f" % r["gap_top12"], "rank_cfg", r["rank_cfg"], "rank_ref", r["rank_ref"], r["top5"][:3])
print("suspects:", len(sus))
sys.exit(3 if sus else 0)
