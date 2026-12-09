#!/usr/bin/env python3
"""Which divergence points are specific to a proposer and which are shared (the same prompt and token index diverges for several
configurations, i.e. a property of the shared target path, not of one proposer). Input: near_tie.py outputs.
  python3 near_tie_shared.py exact_near_tie.json fast_near_tie.json"""
import collections, json, sys

for path in sys.argv[1:]:
    d = json.load(open(path)); prof = d[0]["profile"]
    print(f"\n### {prof}: {len(d)} divergence points\n")
    argmax = sum(r["rank_ref"] == 1 for r in d)
    print(f"- the no-speculation (C3) token is the teacher-forced argmax at {argmax} of {len(d)} points "
          f"(rank 2: {sum(r['rank_ref'] == 2 for r in d)}, rank 3 or lower: {sum(r['rank_ref'] >= 3 for r in d)})")
    pos = collections.defaultdict(list)
    for r in d: pos[(r["id"], r["index"])].append(r)
    shared = {k: v for k, v in pos.items() if len(v) > 1}
    print(f"- {len(pos)} distinct (prompt, token index) positions; {len(shared)} of them diverge for two or more configurations")
    sus = [r for r in d if r["verdict"] == "suspect"]
    sp = collections.defaultdict(list)
    for r in sus: sp[(r["id"], r["index"])].append(r["cfg"])
    print(f"- {len(sus)} suspect rows at {len(sp)} distinct positions; suspect positions that more than one configuration hits: "
          f"{sum(len(v) > 1 for v in sp.values())}; positions where **only D1** is suspect: {sum(v == ['D1'] for v in sp.values())}, only C0: {sum(v == ['C0'] for v in sp.values())}, only C1: {sum(v == ['C1'] for v in sp.values())}")
    print("\n| position | configurations suspect there | C3 token rank | argmax logprob | chosen-token logprob |\n|---|---|---|---|---|")
    for (i, ix), cfgs in sorted(sp.items()):
        rows = [r for r in sus if (r["id"], r["index"]) == (i, ix)]
        r0 = rows[0]; lp = {t[0]: t[1] for t in r0["top5"]}
        print(f"| {i} @ {ix} | {', '.join(cfgs)} | {r0['rank_ref']} | {r0['top5'][0][1]} | {', '.join(str(lp.get(r['cfg_token'], '<top5')) for r in rows)} |")
