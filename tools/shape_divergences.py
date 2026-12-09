#!/usr/bin/env python3
"""Divergence records (the format of l2_compare.py's divergences.json) between two L2 runs of the SAME configuration under different
execution shapes: the first run is the reference, the second the 'configuration' (cfg label given), repetition 0 of both.
  python3 shape_divergences.py LABEL REF_L2.json CFG_L2.json OUT.json     e.g. C3@c4 l2_conc1.json l2_conc4.json c3_shape_divergences.json
Used as the calibration of near_tie.py: no proposer is involved, so the margins of these points are the target's own shape-to-shape spread."""
import json, os, sys
label, ref_p, cfg_p, out_p = sys.argv[1:5]
if os.path.exists(out_p): sys.exit(f"{out_p} exists: raw results are never overwritten")
def load(p): return {r["id"]: r for r in json.load(open(p))["runs"] if r["rep"] == 0}
ref, cfg = load(ref_p), load(cfg_p); out = []
for i in ref:
    if i not in cfg: continue
    x, y = cfg[i]["token_ids"], ref[i]["token_ids"]
    k = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), None)
    if k is not None:
        out.append(dict(cfg=label, id=i, prompt_token_ids=cfg[i]["prompt_token_ids"], prefix=y[:k], cfg_token=x[k], ref_token=y[k], index=k))
json.dump(out, open(out_p, "w")); print(label, "divergence points:", len(out), "of", len(ref))
