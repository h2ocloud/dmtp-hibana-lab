#!/usr/bin/env python3
"""L2 run for ONE running Hibana test server (the prefix cache is flushed before every request): every prompt of prompts.jsonl (zh+code+long), greedy, thinking off (the chat
template's empty think block is part of the rendered prompt), `max_tokens` 256, one request at a time, `--reps` repetitions.
Uses /v1/completions with `return_token_ids` so the comparison is on token ids, not on text. Stdlib only; refuses port 39301.

  python3 l2_run.py --base http://127.0.0.1:39321 --cfg D1_dmtp --out raw/w1/exact/D1_dmtp --reps 2
"""
import argparse, hashlib, json, os, sys, time, urllib.request

def post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.load(r)

def flush(base):  # the reply body is not necessarily JSON
    req = urllib.request.Request(base + "/flush_cache", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r: r.read()

def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r: return json.load(r)

def render(prompt):  # Qwen chat template, thinking off (the same text profiling/flashnext_round.py::chat_ids encodes)
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--cfg", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.jsonl"))
    ap.add_argument("--cats", default="zh,code,long"); ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--conc", type=int, default=1, help="requests in flight together (groups of up to this many, never two long prompts in a group; "
                    "the cache is flushed before each group)")
    ap.add_argument("--out-name", default="l2.json", help="file name inside --out (never overwritten: an existing file stops the run)")
    a = ap.parse_args()
    if ":39301" in a.base: sys.exit("refusing to talk to the production port 39301")
    os.makedirs(a.out, exist_ok=True)
    prompts = [json.loads(l) for l in open(a.prompts, encoding="utf-8") if l.strip()]
    prompts = [p for p in prompts if p["cat"] in a.cats.split(",")]
    model = get(a.base + "/v1/models")["data"][0]["id"]
    info0 = get(a.base + "/get_server_info")
    runs = []
    out_path = os.path.join(a.out, a.out_name)
    if os.path.exists(out_path): sys.exit(f"{out_path} exists: raw results are never overwritten")
    groups, cur = [], []
    for p in prompts:   # groups of up to --conc, no two long prompts together (they share a prefix that the cache would reuse)
        if len(cur) >= a.conc or (p["cat"] == "long" and any(q["cat"] == "long" for q in cur)): groups.append(cur); cur = []
        cur.append(p)
    if cur: groups.append(cur)
    def one(rep, p):
        t0 = time.perf_counter()
        r = post(a.base + "/v1/completions", dict(model=model, prompt=render(p["prompt"]), max_tokens=a.max_tokens, temperature=0,
                                                  accept_top_k=1, return_token_ids=True))
        c = r["choices"][0]
        return dict(rep=rep, id=p["id"], cat=p["cat"], conc=a.conc, prompt_token_ids=c["prompt_token_ids"], token_ids=c["token_ids"],
                    finish_reason=c.get("finish_reason"), text=c.get("text"), usage=r.get("usage"), seconds=time.perf_counter() - t0,
                    out_sha256=hashlib.sha256(json.dumps(c["token_ids"]).encode()).hexdigest())
    from concurrent.futures import ThreadPoolExecutor
    for rep in range(a.reps):
        for g in groups:
            flush(a.base)   # every group starts cold: a cached prefix takes another prefill path (docs/operations.md#numerical-limits)
            with ThreadPoolExecutor(len(g)) as ex: res = list(ex.map(lambda p: one(rep, p), g))
            for r in res: print(a.cfg, rep, r["id"], len(r["token_ids"]), "tokens", f"{r['seconds']:.1f}s", f"conc={a.conc}", flush=True)
            runs += res
    info1 = get(a.base + "/get_server_info")
    json.dump(dict(cfg=a.cfg, base=a.base, model=model, max_tokens=a.max_tokens, prompts_sha256=hashlib.sha256(open(a.prompts, "rb").read()).hexdigest(),
                   server_info_start=info0, server_info_end=info1, runs=runs), open(out_path, "w"), ensure_ascii=False)

if __name__ == "__main__":
    main()
