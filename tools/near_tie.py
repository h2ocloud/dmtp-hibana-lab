#!/usr/bin/env python3
"""Teacher-forced near-tie check for the L2 divergences (runs IN PROCESS on the test host, spec 0, no CUDA graphs; the server
is not running then). For each divergence {prompt ids, shared prefix, cfg_token, ref_token} it prefills prompt+prefix and
reads the target's next-token log-probabilities: top-1/top-2 gap, the rank of each side's token, and the gap between them.
Verdict (PLAN 6, L2 (3)): near-tie if gap(top1, top2) < 0.5 nats or the configuration's token is top-2 or the log-prob
difference between the two tokens is < 0.5; otherwise 'suspect' (a divergence with a clear margin is a bug to chase).
Caveat: the prefill path's arithmetic is not the decode path's; the margin is an estimate of how near the tie is.

  python3 near_tie.py DIVERGENCES.json OUT.json
"""
import json, sys, torch

def main():
    src, dst = sys.argv[1], sys.argv[2]
    items = json.load(open(src))
    from hibana.engine.run import _load
    from hibana.engine.sampler import SamplingParams
    model, ex, tok = _load(graphs=False, spec=0)
    captured = []
    inner = ex.sampler.sample
    def sample(logits, *a, **k):
        captured.append(torch.log_softmax(logits.detach().float()[-1], -1).cpu())
        return inner(logits, *a, **k)
    ex.sampler.sample = sample
    out = []
    for it in items:
        captured.clear(); ex.flush_cache()
        ex.generate(it["prompt_token_ids"] + it["prefix"], SamplingParams(max_new_tokens=1, temperature=0.0))
        lp = captured[0]
        top = torch.topk(lp, 5)
        order = top.indices.tolist()
        rank = lambda t: order.index(t) + 1 if t in order else int((lp > lp[t]).sum()) + 1
        gap12 = float(top.values[0] - top.values[1]); gap_xy = float(abs(lp[it["cfg_token"]] - lp[it["ref_token"]]))
        verdict = "near-tie" if (gap12 < 0.5 or rank(it["cfg_token"]) <= 2 or gap_xy < 0.5) else "suspect"
        out.append(dict(cfg=it["cfg"], id=it["id"], index=it["index"], cfg_token=it["cfg_token"], ref_token=it["ref_token"],
                        rank_cfg=rank(it["cfg_token"]), rank_ref=rank(it["ref_token"]), gap_top12=gap12, gap_cfg_ref=gap_xy,
                        top5=[(int(i), round(float(v), 4), tok.decode([int(i)])) for i, v in zip(top.indices, top.values)],
                        cfg_text=tok.decode([it["cfg_token"]]), ref_text=tok.decode([it["ref_token"]]), verdict=verdict))
        print(out[-1]["cfg"], out[-1]["id"], out[-1]["index"], out[-1]["verdict"], f"gap12={gap12:.3f} gap_xy={gap_xy:.3f}", flush=True)
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
