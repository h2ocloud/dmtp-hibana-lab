#!/usr/bin/env python3
"""CPU self-test of trace_stats.py. Traces are written by hibana's own TraceSink when it can be imported (HIBANA_REPO, default ../../hibana-dmtp),
otherwise hand-written in the same jsonl format; expected values are computed by hand (see the comments).
  python3 test_trace_stats.py"""
import json, os, sys, tempfile, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import trace_stats

# a configuration with 3 drafted tokens per round; rounds per request: a = accepted drafted tokens
REQS = [("zh", [10, 11, 12], [0, 1, 3, 2]), ("code", [20, 21], [3, 0, 1, 3])]

def rounds_for(a_values):
    out = []
    for n, a in enumerate(a_values):
        y = [100 + n, 200 + n, 300 + n]
        z = [y[j] if j < a else y[j] + 1 for j in range(3)] + [999]          # target picks agree with the draft up to a, then differ; z[3] = bonus row
        if a == 0 and n == 1: z[1] = y[1]                                      # request 2, round 1 (a = 0): a later position agrees by chance (m_1 > S_1)
        out.append({"a": a, "y": y, "z": z, "c": z[a]})
    return out

def write_with_sink(directory):
    repo = os.environ.get("HIBANA_REPO", os.path.join(HERE, "..", "..", "hibana-dmtp"))
    sys.path.insert(0, repo)
    from hibana.engine.traces import TraceSink
    sink = TraceSink(directory)
    for i, (cat, prompt, a_values) in enumerate(REQS):
        params = types.SimpleNamespace(max_new_tokens=64, temperature=0.0, top_p=1.0, top_k=0, seed=None, ignore_eos=False, accept_top_k=1,
                                       accept_margin=0.0, accept_soft=0.0, soft_gate=None)
        req = types.SimpleNamespace(request_id=i, t_arrival=0.0, t_finish=1.0, finish_reason="length", prompt_ids=prompt, output_ids=[1, 2, 3],
                                    prefix_len=0, params=params, trace_rounds=rounds_for(a_values))
        assert sink.record(req)
    plain = types.SimpleNamespace(request_id=9, t_arrival=0.0, t_finish=1.0, finish_reason="stop", prompt_ids=[7], output_ids=[1], prefix_len=0,
                                  params=params, trace_rounds=None)
    assert sink.record(plain)                                                  # a request without speculation: counted, no rounds
    sink.close()

def write_by_hand(directory):
    docs = [{"v": 4, "id": i, "reason": "length", "prompt_ids": p, "output_ids": [1, 2, 3], "spec": {"k": 3, "rounds": rounds_for(a)}} for i, (c, p, a) in enumerate(REQS)]
    docs.append({"v": 4, "id": 9, "reason": "stop", "prompt_ids": [7], "output_ids": [1], "spec": None})
    with open(os.path.join(directory, "traces-20261209-000000-0001.jsonl"), "w") as f:
        for d in docs: f.write(json.dumps(d) + "\n")

def close(x, y): return abs(x - y) < 1e-9

with tempfile.TemporaryDirectory() as tmp:
    try: write_with_sink(tmp); how = "hibana TraceSink"
    except Exception as e:
        for f in os.listdir(tmp): os.remove(os.path.join(tmp, f))
        write_by_hand(tmp); how = f"hand-written jsonl ({type(e).__name__})"
    with open(os.path.join(tmp, sorted(os.listdir(tmp))[-1]), "ab") as f: f.write(b'{"v":4,"id":5,"partial')   # a trailing partial line is ignored
    cats = {tuple(p): c for c, p, _ in REQS}
    r = trace_stats.analyse(tmp, 0, cats)
    # rounds a = [0,1,3,2, 3,0,1,3]: tokens/round = (1+2+4+3 + 4+1+2+4)/8 = 21/8; accepted/proposed = 13/24
    assert r["requests"] == 3 and r["requests_with_rounds"] == 2 and r["rounds"] == 8, r
    assert close(r["tokens_per_round"], 21 / 8) and close(r["proposals_per_round"], 3) and close(r["accepted_over_proposed"], 13 / 24)
    q = [p["q"] for p in r["positions"]]
    # position 0: reached 8, accepted (a>0) 6; position 1: reached (a>=1) 6, accepted (a>1) 4; position 2: reached 4, accepted (a>2) 3
    assert close(q[0], 6 / 8) and close(q[1], 4 / 6) and close(q[2], 3 / 4), q
    assert [p["reached"] for p in r["positions"]] == [8, 6, 4]
    assert close(r["positions"][0]["survival"], 6 / 8) and close(r["positions"][1]["survival"], 4 / 8) and close(r["positions"][2]["survival"], 3 / 8)
    m = [p["match_given_own_prefix"] for p in r["positions"]]
    assert close(m[0], 6 / 8) and close(m[1], 5 / 8) and close(m[2], 3 / 8), m            # m_1 = 5/8: one round agrees after a miss
    assert r["accept_length_histogram"] == {"0": 2, "1": 2, "2": 1, "3": 3}, r["accept_length_histogram"]
    assert close(r["tokens_per_round_by_category"]["zh"], (1 + 2 + 4 + 3) / 4) and close(r["tokens_per_round_by_category"]["code"], (4 + 1 + 2 + 4) / 4)
    assert r["reasons"] == {"length": 2, "stop": 1}
    r2 = trace_stats.analyse(tmp, 1, None)                                                  # skip the first request (a warm-up)
    assert r2["requests"] == 2 and r2["rounds"] == 4 and close(r2["tokens_per_round"], 11 / 4)
    # windows: only requests that finished inside a measured pass count (hand-stamped records, 10 s apart)
    with tempfile.TemporaryDirectory() as wd:
        with open(os.path.join(wd, "traces-20261209-000000-0001.jsonl"), "w") as f:
            for i, fin in enumerate((100.0, 110.0, 120.0)):
                f.write(json.dumps({"v": 4, "id": i, "reason": "length", "finish": fin, "prompt_ids": [i], "output_ids": [1],
                                    "spec": {"k": 3, "rounds": rounds_for([i, 1])}}) + "\n")
        assert trace_stats.analyse(wd, 0, None, windows=[(105.0, 115.0)])["requests"] == 1
        assert trace_stats.analyse(wd, 0, None, windows=[(95.0, 101.0), (119.0, 125.0)])["requests"] == 2
        assert trace_stats.analyse(wd, 0, None, windows=[(0.0, 1.0)])["requests"] == 0
        assert trace_stats.analyse(wd, 0, None)["requests"] == 3
    bd = os.path.join(tmp, "bench"); os.makedirs(bd)
    json.dump({"warmup": True, "t_start": 1.0, "t_end": 2.0}, open(os.path.join(bd, "c1_pass0.json"), "w"))
    json.dump({"warmup": False, "t_start": 3.0, "t_end": 4.0}, open(os.path.join(bd, "c1_pass1.json"), "w"))
    assert trace_stats.bench_windows(bd, 1) == [(3.0, 4.0)] and trace_stats.bench_windows(bd, 4) == []
    import gzip, shutil                                                                       # a gzip-compressed trace file reads the same
    for f in [f for f in os.listdir(tmp) if f.endswith(".jsonl")]:
        with open(os.path.join(tmp, f), "rb") as src, gzip.open(os.path.join(tmp, f + ".gz"), "wb") as dst: shutil.copyfileobj(src, dst)
        os.remove(os.path.join(tmp, f))
    assert trace_stats.analyse(tmp, 0, cats)["rounds"] == 8
    print("trace_stats self-test ok; traces written by", how)
