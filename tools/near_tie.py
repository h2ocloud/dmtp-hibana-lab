#!/usr/bin/env python3
"""Teacher-forced near-tie check for the L2 divergences. Runs IN PROCESS on the test host (the server is not running then): the
target with no speculation (spec 0, eager), settings resolved exactly as `hibana engine` would for the given profile.
For each divergence {prompt ids, shared prefix, cfg_token, ref_token} it prefills prompt+prefix and reads the target's
next-token log-probabilities: top-1/top-2 gap, the rank of each side's token, the gap between the two tokens.
Verdict (DECISIONS-P3 3): 'near-tie' if the top-1/top-2 gap < 0.5 nats OR the configuration's token is the top-1 or top-2 of
the teacher-forced distribution; otherwise 'suspect' (a divergence with a clear margin: stop and ask).
Caveat: the prefill path's arithmetic is not the decode path's; the margin estimates how near the tie is.

  python3 near_tie.py --profile exact|fast DIVERGENCES.json OUT.json
"""
import argparse, collections, json, os, sys, types

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--profile", required=True, choices=("exact", "fast"))
    ap.add_argument("src"); ap.add_argument("dst"); a = ap.parse_args()
    items = json.load(open(a.src))
    os.environ.update(HIBANA_PROFILE=a.profile, HIBANA_SPEC="0", HIBANA_TARGET="qwen4", HIBANA_MAX_BATCH="8", HIBANA_VISION="1",
                      HIBANA_HOST_FLOOR_GIB="22")   # as the serve cells: without it the pool planner leaves only 6 GiB (W2: MemAvailable fell to 2.0 GiB)
    if a.profile == "exact": os.environ["HIBANA_STABLE_NUMERICS"] = "1"
    from hibana.cli import resolved_engine_env
    args = types.SimpleNamespace(target="qwen4", tp=1, verify_state=None, host=None, port=None, proposer=None, spec=None, draft_precision=None,
                                 max_batch=None, context_length=None, spec_depths=None, accept_default=None, service=None, draft=None)
    os.environ.update(resolved_engine_env(args))
    import torch
    from hibana.engine.run import _load
    from hibana.engine.sampler import SamplingParams
    model, ex, tok = _load(graphs=False, spec=0)
    captured = []
    inner = ex.sampler.sample
    def sample(logits, *x, **k):
        captured.append(torch.log_softmax(logits.detach().float()[-1], -1).cpu())
        return inner(logits, *x, **k)
    ex.sampler.sample = sample
    out = []
    for it in items:
        captured.clear(); ex.flush_cache()
        ex.generate(it["prompt_token_ids"] + it["prefix"], SamplingParams(max_new_tokens=1, temperature=0.0))
        lp = captured[0]; top = torch.topk(lp, 5); order = top.indices.tolist()
        rank = lambda t: order.index(t) + 1 if t in order else int((lp > lp[t]).sum()) + 1
        gap12 = float(top.values[0] - top.values[1]); gap_xy = float(abs(lp[it["cfg_token"]] - lp[it["ref_token"]]))
        verdict = "near-tie" if (gap12 < 0.5 or rank(it["cfg_token"]) <= 2) else "suspect"
        out.append(dict(profile=a.profile, cfg=it["cfg"], id=it["id"], index=it["index"], cfg_token=it["cfg_token"], ref_token=it["ref_token"],
                        rank_cfg=rank(it["cfg_token"]), rank_ref=rank(it["ref_token"]), gap_top12=gap12, gap_cfg_ref=gap_xy,
                        top5=[(int(i), round(float(v), 4), tok.decode([int(i)])) for i, v in zip(top.indices, top.values)],
                        cfg_text=tok.decode([it["cfg_token"]]), ref_text=tok.decode([it["ref_token"]]), verdict=verdict))
        print(out[-1]["cfg"], out[-1]["id"], out[-1]["index"], out[-1]["verdict"], f"gap12={gap12:.3f} gap_xy={gap_xy:.3f} rank_cfg={out[-1]['rank_cfg']}", flush=True)
        json.dump(out, open(a.dst, "w"), ensure_ascii=False, indent=1)   # rewritten as it grows: a crash keeps what was done
    by = collections.defaultdict(lambda: collections.Counter())
    for r in out:
        by[r["cfg"]][r["verdict"]] += 1; by[r["cfg"]]["index<=1" if r["index"] <= 1 else "index>1"] += 1
        if r["index"] == 1: by[r["cfg"]]["index1_" + r["verdict"]] += 1
    print("SUMMARY", a.profile, {k: dict(v) for k, v in by.items()}, flush=True)

if __name__ == "__main__":
    main()
