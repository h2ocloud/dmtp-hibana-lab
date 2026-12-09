#!/usr/bin/env python3
"""L2 comparison. python3 l2_compare.py RAWDIR REF_CFG CFG [CFG ...]  with RAWDIR/<cfg>/l2.json from l2_run.py.
Prints per config: repeatability (rep 0 == rep 1), identical-question count against the reference (rep 0), first divergence
token for each mismatch; writes RAWDIR/l2_summary.json and RAWDIR/divergences.json (input of near_tie.py)."""
import json, sys, os

def load(raw, cfg):
    d = json.load(open(os.path.join(raw, cfg, "l2.json")))
    by = {}
    for r in d["runs"]: by.setdefault(r["id"], {})[r["rep"]] = r
    return d, by

def first_diff(x, y):
    n = min(len(x), len(y))
    return next((i for i in range(n) if x[i] != y[i]), None if len(x) == len(y) else n)

def main():
    raw, ref, cfgs = sys.argv[1], sys.argv[2], sys.argv[3:]
    _, refby = load(raw, ref)
    ids = list(refby)
    summary, divergences = {}, []
    for cfg in [ref] + cfgs:
        d, by = load(raw, cfg)
        rep = {i: (by[i].get(0, {}).get("token_ids") == by[i].get(1, {}).get("token_ids")) for i in ids if i in by and 1 in by[i]}
        row = dict(cfg=cfg, repeatable=sum(rep.values()), of=len(rep), spec_stats_end=(d["server_info_end"] or {}).get("spec_stats"))
        if cfg != ref:
            same, miss = 0, []
            for i in ids:
                if i not in by: continue
                x, y = by[i][0]["token_ids"], refby[i][0]["token_ids"]
                k = first_diff(x, y)
                if k is None: same += 1
                else:
                    miss.append(dict(id=i, first_diff_token=k, len=len(x), ref_len=len(y)))
                    if k < min(len(x), len(y)):
                        divergences.append(dict(cfg=cfg, id=i, prompt_token_ids=by[i][0]["prompt_token_ids"], prefix=y[:k], cfg_token=x[k], ref_token=y[k], index=k))
            row.update(identical=same, of_ref=len(ids), mismatches=miss)
        summary[cfg] = row
        print(cfg, {k: v for k, v in row.items() if k not in ("mismatches", "spec_stats_end")})
        for m in row.get("mismatches", []): print("   ", m)
    json.dump(summary, open(os.path.join(raw, "l2_summary.json"), "w"), indent=1)
    json.dump(divergences, open(os.path.join(raw, "divergences.json"), "w"))
    others = [summary[c]["identical"] for c in cfgs if c != "D1_dmtp" and "identical" in summary[c]]
    if "D1_dmtp" in summary and others:
        print("D1 identical", summary["D1_dmtp"]["identical"], ">= min(others)", min(others), "->", summary["D1_dmtp"]["identical"] >= min(others))

if __name__ == "__main__":
    main()
