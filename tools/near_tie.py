#!/usr/bin/env python3
"""Teacher-forced near-tie check for L2 divergences. Runs IN PROCESS on the test host (the server is not running then): the
target with no speculation (spec 0), settings resolved exactly as `hibana serve` would for the profile.
For each divergence {prompt ids, shared prefix, cfg_token, ref_token} it reads the target's next-token log-probabilities after
prompt+prefix and records the top-1/top-2 gap, the rank of each side's token and the gap between the two tokens. Two ways to get them:

  prefill  one prefill over prompt+prefix (W2). Its arithmetic is not the decode path's: in W2 the no-speculation reference token
           itself was not this distribution's argmax at 29 of 48 exact-profile points.
  replay   prefill the prompt, then push the recorded prefix through the DECODE path one token at a time (spec 0; the sampler is
           told which token to take), and read the logits of the last step. This is the computation the no-speculation run did
           for that token, so the reference token should be the argmax at every point ("replay validity"); where it is not, the
           replay is not faithful there and its verdict means nothing.

Verdict (DECISIONS-P3 3): 'near-tie' if the top-1/top-2 gap < 0.5 nats OR the configuration's token is the top-1 or top-2 of the
distribution; otherwise 'suspect'.

  python3 near_tie.py --profile exact|fast [--modes prefill,replay] [--graphs] DIVERGENCES.json OUT.json
"""
import argparse, collections, json, os, sys, types

class Forcer:
    """Wraps ex.sampler.sample: optionally returns a recorded token instead of the sampled one, and keeps the log-probabilities of the
    first call that is not forced."""
    def __init__(self, ex, torch):
        self.ex, self.torch, self.inner = ex, torch, ex.sampler.sample
        self.forced, self.calls, self.captured = [], 0, None
        ex.sampler.sample = self

    def __call__(self, logits, *a, **k):
        out = self.inner(logits, *a, **k)
        i = self.calls; self.calls += 1
        if i < len(self.forced):
            out = out.clone(); out.fill_(self.forced[i])
        elif self.captured is None:
            self.captured = self.torch.log_softmax(logits.detach().float()[-1], -1).cpu()
        return out

    def run(self, ids, prefix, mode, params_cls):
        self.ex.flush_cache(); self.calls = 0; self.captured = None
        if mode == "prefill":
            self.forced = []; prompt = list(ids) + list(prefix); n = 1
        elif mode == "replay":
            self.forced = list(prefix); prompt = list(ids); n = len(prefix) + 1
        else:
            raise ValueError(mode)
        self.ex.generate(prompt, params_cls(max_new_tokens=n, temperature=0.0))
        if self.captured is None:
            raise RuntimeError(f"{mode}: the request ended before the position to read (a recorded token ended it?)")
        return self.captured

def judge(torch, lp, cfg_token, ref_token, tok):
    top = torch.topk(lp, 5); order = top.indices.tolist()
    rank = lambda t: order.index(t) + 1 if t in order else int((lp > lp[t]).sum()) + 1
    gap12 = float(top.values[0] - top.values[1]); gap_xy = float(abs(lp[cfg_token] - lp[ref_token]))
    verdict = "near-tie" if (gap12 < 0.5 or rank(cfg_token) <= 2) else "suspect"
    return dict(rank_cfg=rank(cfg_token), rank_ref=rank(ref_token), gap_top12=gap12, gap_cfg_ref=gap_xy,
                lp_cfg=float(lp[cfg_token]), lp_ref=float(lp[ref_token]), lp_top1=float(top.values[0]),
                top5=[(int(i), round(float(v), 4), tok.decode([int(i)])) for i, v in zip(top.indices, top.values)],
                cfg_text=tok.decode([cfg_token]), ref_text=tok.decode([ref_token]), verdict=verdict)

def summarize(out):
    by = collections.defaultdict(collections.Counter)
    for r in out:
        k = (r["profile"], r["mode"], r["cfg"]); by[k][r["verdict"]] += 1; by[k]["ref_is_argmax"] += r["rank_ref"] == 1
        if r["index"] == 1: by[k]["index1"] += 1
    return {"/".join(k): dict(v) for k, v in by.items()}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--profile", required=True, choices=("exact", "fast"))
    ap.add_argument("--modes", default="prefill", help="comma list of prefill, replay")
    ap.add_argument("--graphs", action="store_true", help="capture the decode CUDA graphs first, so replay decodes as the server does")
    ap.add_argument("src"); ap.add_argument("dst"); a = ap.parse_args()
    modes = a.modes.split(","); items = json.load(open(a.src))
    if os.path.exists(a.dst): sys.exit(f"{a.dst} exists: raw results are never overwritten")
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
    model, ex, tok = _load(graphs=a.graphs, spec=0)
    forcer = Forcer(ex, torch)
    out = []
    for it in items:
        for mode in modes:
            lp = forcer.run(it["prompt_token_ids"], it["prefix"], mode, SamplingParams)
            out.append(dict(profile=a.profile, mode=mode, cfg=it["cfg"], id=it["id"], index=it["index"], cfg_token=it["cfg_token"],
                            ref_token=it["ref_token"], **judge(torch, lp, it["cfg_token"], it["ref_token"], tok)))
            r = out[-1]
            print(r["mode"], r["cfg"], r["id"], r["index"], r["verdict"], f"gap12={r['gap_top12']:.3f} rank_ref={r['rank_ref']} rank_cfg={r['rank_cfg']}", flush=True)
        json.dump(out, open(a.dst, "w"), ensure_ascii=False, indent=1)   # rewritten as it grows: a crash keeps what was done
    print("SUMMARY", json.dumps(summarize(out)), flush=True)

if __name__ == "__main__":
    main()
