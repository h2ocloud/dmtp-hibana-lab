#!/usr/bin/env python3
"""Summarise near_tie.py outputs and apply a gate.
  python3 near_tie_gate.py [--rule v1|v2] [--mode prefill|replay] exact_near_tie.json fast_near_tie.json

v1 (DECISIONS-P3 3, used in W2): exit 3 if ANY divergence is a 'suspect' (clear margin, the configuration's token not top-2).
v2 (PROPOSED for W2b, notes/w2b-proposal.md; evaluated on --mode replay rows, per profile, written before the data):
  1. replay validity: the no-speculation reference token must be the replay's argmax at >= 95 % of the points (pooled over configurations);
     otherwise exit 4 (the replay is not faithful: the gate is unresolved and nothing continues).
  2. exit 3 if the DMTP configuration D1 has more suspect points than max(C0, C1) + 1.
  3. exit 3 if D1 has a point whose token is outside the replay's top 3 (rank >= 4) while neither C0 nor C1 has such a point.
  Points where only D1 is suspect are listed for the report either way. Rows whose cfg starts with 'C3@' (C3 under another execution shape:
  the calibration) are reported, never gated.
Exit 0 = pass. Both rules print the per-profile, per-configuration table and the token-index-1 subset."""
import argparse, collections, json, sys

ap = argparse.ArgumentParser(); ap.add_argument("--rule", default="v1", choices=("v1", "v2")); ap.add_argument("--mode", default=None)
ap.add_argument("files", nargs="+"); a = ap.parse_args()
mode = a.mode or ("replay" if a.rule == "v2" else "prefill")
rows = [r for p in a.files for r in json.load(open(p)) if r.get("mode", "prefill") == mode]
agg = collections.defaultdict(collections.Counter)
for r in rows:
    k = (r["profile"], r["cfg"]); agg[k]["n"] += 1; agg[k][r["verdict"]] += 1; agg[k]["ref_argmax"] += r["rank_ref"] == 1
    if r["index"] == 1:
        agg[k]["idx1_n"] += 1; agg[k]["idx1_" + r["verdict"]] += 1
    if r["index"] == 0: agg[k]["idx0_n"] += 1
print(f"mode: {mode}, rule: {a.rule}")
print("| profile | cfg | divergence points | near-tie | suspect | near-tie ratio | reference token is the argmax | token index 1: points | index 1 near-tie | index 0 divergences |")
print("|---|---|---|---|---|---|---|---|---|---|")
for (prof, cfg), c in sorted(agg.items()):
    print(f"| {prof} | {cfg} | {c['n']} | {c['near-tie']} | {c['suspect']} | {c['near-tie'] / c['n']:.2f} | {c['ref_argmax']}/{c['n']} | {c['idx1_n']} | {c['idx1_near-tie']} | {c['idx0_n']} |")
sus = [r for r in rows if r["verdict"] == "suspect"]
for r in sus:
    print("SUSPECT", r["profile"], r["cfg"], r["id"], "index", r["index"], "gap12 %.3f" % r["gap_top12"], "rank_cfg", r["rank_cfg"], "rank_ref", r["rank_ref"], r["top5"][:3])
print("suspects:", len(sus))
if a.rule == "v1":
    sys.exit(3 if sus else 0)

code = 0
for prof in sorted({r["profile"] for r in rows}):
    pr = [r for r in rows if r["profile"] == prof and not r["cfg"].startswith("C3@")]
    valid = sum(r["rank_ref"] == 1 for r in pr) / max(1, len(pr))
    print(f"[{prof}] replay validity (reference token is the argmax): {valid:.3f} over {len(pr)} points")
    if valid < 0.95:
        print(f"[{prof}] REPLAY NOT FAITHFUL (< 0.95): gate unresolved"); code = max(code, 4); continue
    s = collections.Counter(r["cfg"] for r in pr if r["verdict"] == "suspect")
    far = collections.Counter(r["cfg"] for r in pr if r["rank_cfg"] >= 4)
    print(f"[{prof}] suspects per configuration: {dict(s)}; points outside the top 3: {dict(far)}")
    if s["D1"] > max(s["C0"], s["C1"]) + 1:
        print(f"[{prof}] STOP: D1 has {s['D1']} suspects, more than max(C0, C1) + 1 = {max(s['C0'], s['C1']) + 1}"); code = max(code, 3)
    if far["D1"] and not far["C0"] and not far["C1"]:
        print(f"[{prof}] STOP: D1 has {far['D1']} point(s) outside the top 3 and neither C0 nor C1 has one"); code = max(code, 3)
    where = collections.defaultdict(set)
    for r in pr:
        if r["verdict"] == "suspect": where[(r["id"], r["index"])].add(r["cfg"])
    only = sorted(f"{k[0]}@{k[1]}" for k, v in where.items() if v == {"D1"})
    print(f"[{prof}] positions where only D1 is suspect (for the report): {only}")
    cal = [r for r in rows if r["profile"] == prof and r["cfg"].startswith("C3@")]
    if cal:
        print(f"[{prof}] calibration (C3 under another shape): {len(cal)} points, suspects {sum(r['verdict'] == 'suspect' for r in cal)}, reference is the argmax at {sum(r['rank_ref'] == 1 for r in cal)}")
print("gate v2:", {0: "pass", 3: "STOP (D1 specific)", 4: "unresolved (replay invalid)"}[code])
sys.exit(code)
