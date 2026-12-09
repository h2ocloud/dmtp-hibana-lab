#!/usr/bin/env python3
"""CPU self-test of near_tie.py's Forcer/judge against a fake executor whose prefill path and decode path disagree.
  python3 test_near_tie.py      (needs torch only)"""
import dataclasses, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from near_tie import Forcer, judge

V = 40

@dataclasses.dataclass
class Params:
    max_new_tokens: int
    temperature: float = 0.0

class Sampler:
    def sample(self, logits, params, gens, masks): return logits.argmax(-1)   # greedy; shape [n]

def logits_for(ctx, path):
    g = torch.Generator().manual_seed(abs(hash(tuple(ctx))) % (2 ** 31))
    base = torch.randn(V, generator=g) * 2.0
    g2 = torch.Generator().manual_seed(abs(hash((tuple(ctx), path))) % (2 ** 31))
    return base + torch.randn(V, generator=g2) * 1.2        # each path adds its own arithmetic noise

class FakeEx:
    def __init__(self): self.sampler = Sampler(); self.flushed = 0; self.contexts = []
    def flush_cache(self): self.flushed += 1
    def generate(self, ids, params):
        out = []
        for step in range(params.max_new_tokens):
            ctx = list(ids) + out
            lg = logits_for(ctx, "prefill" if step == 0 else "decode")   # the first token comes from the prefill, the rest from decode steps
            self.contexts.append(list(ctx))
            tok = int(self.sampler.sample(lg.unsqueeze(0), [params], [None], None)[0])
            out.append(tok)

class Tok:
    def decode(self, ids): return "".join(chr(97 + i % 26) for i in ids)

ex = FakeEx(); f = Forcer(ex, torch); tok = Tok()
prompts = [[1, 2, 3, 4, 5], [9, 8, 7], list(range(10, 30))]
n_diff = 0; n = 0
for prompt in prompts:
    # the "no-speculation run": greedy tokens y from the same fake executor with the sampler unforced
    f.forced = []; ex.contexts.clear(); calls0 = f.calls = 0
    y = []
    for step in range(8):                       # replicate generate() by hand so we can read y
        lg = logits_for(prompt + y, "prefill" if step == 0 else "decode"); y.append(int(lg.argmax()))
    for k in range(1, 7):
        prefix, ref = y[:k], y[k]
        cfg = (ref + 1) % V
        # replay reproduces the decode-path computation: the reference token must be the argmax, on the recorded context
        ex.contexts.clear(); lp = f.run(prompt, prefix, "replay", Params)
        assert ex.contexts[-1] == prompt + prefix, ("replay context", ex.contexts[-1], prompt + prefix)
        assert ex.contexts[0] == prompt and len(ex.contexts) == k + 1
        j = judge(torch, lp, cfg, ref, tok)
        assert j["rank_ref"] == 1, ("replay must reproduce the reference token as argmax", prompt, k, j["rank_ref"])
        # prefill mode: one pass over prompt+prefix, a different computation for k >= 1
        ex.contexts.clear(); lp2 = f.run(prompt, prefix, "prefill", Params)
        assert ex.contexts == [prompt + prefix]
        j2 = judge(torch, lp2, cfg, ref, tok); n += 1; n_diff += j2["rank_ref"] != 1
        assert abs(float(lp2.exp().sum()) - 1) < 1e-4 and abs(float(lp.exp().sum()) - 1) < 1e-4
        assert ex.flushed >= 1
assert n_diff >= 2, f"the fake paths should disagree at some points (prefill rank_ref != 1 at {n_diff} of {n}); the test would not discriminate"
# judge(): verdict rules
lp = torch.log_softmax(torch.tensor([5.0, 4.9, 1.0, 0.0] + [-5.0] * (V - 4)), -1)
assert judge(torch, lp, 3, 0, tok)["verdict"] == "near-tie"              # top-1 and top-2 within 0.5 nats
lp = torch.log_softmax(torch.tensor([5.0, 2.0, 1.0, 0.0] + [-5.0] * (V - 4)), -1)
assert judge(torch, lp, 1, 0, tok)["verdict"] == "near-tie"              # the configuration's token is top-2
assert judge(torch, lp, 2, 0, tok)["verdict"] == "suspect"               # rank 3, clear margin
assert judge(torch, lp, 2, 0, tok)["rank_cfg"] == 3
print(f"near_tie self-test ok: replay reproduced the reference at all {n} points; prefill disagreed at {n_diff}")
