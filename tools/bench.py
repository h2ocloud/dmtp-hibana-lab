#!/usr/bin/env python3
"""Fixed-prompt streaming benchmark for one running Hibana test server (stdlib only). Talks ONLY to --base (the test
port, e.g. http://127.0.0.1:39321); refuses port 39301. Greedy (temperature 0), thinking off by default.

  python3 bench.py --base http://127.0.0.1:39321 --cfg C2_mtp_new --prompts prompts.jsonl --out raw/C2_mtp_new \
      --conc 1,4,8 --passes 3 [--thinking] [--abort-temp 82] [--min-avail-gib 8]

Per request it logs: ttft_s, decode_tps = (completion_tokens-1)/(t_last-t_first), completion_tokens, prompt_tokens,
finish_reason, sha256+full text of the output, raw usage. Per cell it logs /get_server_info `spec_stats` before/after
(deltas -> acceptance = accepted/proposed, tokens_per_round = emitted/rounds), min MemAvailable, max GPU temp.
Pass 1 of every cell is a warm-up (flagged, excluded from the summary). Exit 3 = safety abort (temp / memory)."""
import argparse, hashlib, json, os, statistics, subprocess, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

def http_json(url, body=None, timeout=60):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.load(r)

def meminfo_avail_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"): return int(line.split()[1]) / 2**20
    return float("nan")

def gpu_sample():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5).stdout.strip().split(",")
        return float(o[0]), float(o[1]), float(o[2])
    except Exception:
        return None

class Monitor(threading.Thread):
    def __init__(self, abort_temp, min_avail):
        super().__init__(daemon=True); self.stop_ev = threading.Event(); self.abort = None
        self.abort_temp, self.min_avail = abort_temp, min_avail; self.rows = []
    def run(self):
        while not self.stop_ev.is_set():
            a = meminfo_avail_gib(); g = gpu_sample(); self.rows.append((time.time(), a, g))
            if g and g[0] >= self.abort_temp: self.abort = f"GPU temp {g[0]} >= {self.abort_temp}"
            if a < self.min_avail: self.abort = f"MemAvailable {a:.1f} GiB < {self.min_avail}"
            self.stop_ev.wait(2.0)
    def window(self, t0, t1):
        rows = [r for r in self.rows if t0 <= r[0] <= t1]
        return dict(min_avail_gib=min((r[1] for r in rows), default=None),
                    max_temp=max((r[2][0] for r in rows if r[2]), default=None),
                    min_sm_clock=min((r[2][2] for r in rows if r[2]), default=None))

def one_request(base, model, p, thinking, mon):
    if mon.abort: return dict(id=p["id"], error="aborted before send: " + mon.abort)
    body = dict(model=model, messages=[{"role": "user", "content": p["prompt"]}], temperature=0, max_tokens=p["max_tokens"],
                stream=True, stream_options={"include_usage": True}, accept_top_k=1)   # accept_top_k=1: exact greedy (docs/api.md)
    body["reasoning_effort"] = "high" if thinking else "none"                          # "none" = thinking off (docs/qwen4.md)
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); tfirst = tlast = None; text = []; usage = None; fin = None
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"): continue
                data = line[5:].strip()
                if data == "[DONE]": break
                ch = json.loads(data)
                if ch.get("usage"): usage = ch["usage"]
                for c in ch.get("choices") or []:
                    d = c.get("delta") or {}
                    piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                    if piece:
                        now = time.perf_counter()
                        if tfirst is None: tfirst = now
                        tlast = now; text.append(piece)
                    if c.get("finish_reason"): fin = c["finish_reason"]
    except Exception as e:
        return dict(id=p["id"], error=repr(e))
    out = "".join(text); ct = (usage or {}).get("completion_tokens")
    res = dict(id=p["id"], cat=p["cat"], ttft_s=None if tfirst is None else tfirst - t0, total_s=time.perf_counter() - t0,
               completion_tokens=ct, prompt_tokens=(usage or {}).get("prompt_tokens"), finish_reason=fin, usage=usage,
               out_sha256=hashlib.sha256(out.encode()).hexdigest(), text=out)
    if tfirst is not None and tlast is not None and ct and ct > 1 and tlast > tfirst:
        res["decode_tps"] = (ct - 1) / (tlast - tfirst)
    if p.get("expect_substr"): res["needle_found"] = p["expect_substr"] in out
    return res

def spec_stats(base):
    try:
        j = http_json(base + "/get_server_info", timeout=20)
        return j.get("spec_stats") or {}, j
    except Exception as e:
        return {"_error": repr(e)}, {}

def med(xs): xs = [x for x in xs if x is not None]; return statistics.median(xs) if xs else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--cfg", required=True)
    ap.add_argument("--prompts", default="prompts.jsonl"); ap.add_argument("--out", required=True)
    ap.add_argument("--conc", default="1,4,8"); ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--cats", default="zh,code,long", help="comma list; use zh,code for a quick run")
    ap.add_argument("--thinking", action="store_true"); ap.add_argument("--abort-temp", type=float, default=82.0)
    ap.add_argument("--min-avail-gib", type=float, default=8.0)
    ap.add_argument("--warmups", type=int, default=1, help="leading passes flagged as warm-up and left out of the summary (0 for an extra measured pass on a warm server)")
    a = ap.parse_args()
    if ":39301" in a.base: sys.exit("refusing to benchmark the production port 39301 from this script")
    os.makedirs(a.out, exist_ok=True)
    prompts = [json.loads(l) for l in open(a.prompts, encoding="utf-8") if l.strip()]
    prompts = [p for p in prompts if p["cat"] in a.cats.split(",")]
    model = http_json(a.base + "/v1/models")["data"][0]["id"]
    mon = Monitor(a.abort_temp, a.min_avail_gib); mon.start()
    summary = dict(cfg=a.cfg, base=a.base, model=model, thinking=a.thinking, prompts_sha256=hashlib.sha256(open(a.prompts, "rb").read()).hexdigest(), cells=[])
    _, info0 = spec_stats(a.base); json.dump(info0, open(f"{a.out}/server_info_start.json", "w"), indent=1)
    for conc in [int(x) for x in a.conc.split(",")]:
        cell = dict(conc=conc, passes=[])
        for ps in range(a.passes):
            s0, _ = spec_stats(a.base); t0 = time.time(); w0 = time.perf_counter()
            with ThreadPoolExecutor(conc) as ex:
                order = prompts * (2 if conc > 1 else 1)           # c>1: two rounds of the set so every worker stays busy
                results = list(ex.map(lambda p: one_request(a.base, model, p, a.thinking, mon), order))
            wall = time.perf_counter() - w0; t1 = time.time(); s1, _ = spec_stats(a.base)
            toks = sum(r.get("completion_tokens") or 0 for r in results if "error" not in r)
            d = {k: (s1.get(k) or 0) - (s0.get(k) or 0) for k in ("rounds", "proposed", "accepted", "emitted") if k in s1 and "_error" not in s1}
            rec = dict(pass_idx=ps, warmup=(ps < a.warmups), wall_s=wall, t_start=t0, t_end=t1, total_completion_tokens=toks, agg_tps=toks / wall if wall else None,
                       spec_delta=d, acceptance=(d["accepted"] / d["proposed"]) if d.get("proposed") else None,
                       tokens_per_round=(d["emitted"] / d["rounds"]) if d.get("rounds") else None,
                       errors=[r for r in results if "error" in r], **mon.window(t0, t1))
            json.dump(dict(rec, results=results), open(f"{a.out}/c{conc}_pass{ps}.json", "w"), ensure_ascii=False)
            rec["per_user_tps_median"] = med([r.get("decode_tps") for r in results])
            rec["ttft_median_s"] = med([r.get("ttft_s") for r in results if r.get("cat") != "long"])
            rec["ttft_long_s"] = {r["id"]: r.get("ttft_s") for r in results if r.get("cat") == "long"}
            rec["prompt_tokens_long"] = {r["id"]: r.get("prompt_tokens") for r in results if r.get("cat") == "long"}
            rec["needle_ok"] = {r["id"]: r.get("needle_found") for r in results if r.get("cat") == "long"}
            cell["passes"].append(rec); print(a.cfg, f"c{conc} pass{ps}" + (" (warm-up)" if ps < a.warmups else ""), json.dumps({k: rec[k] for k in ("agg_tps", "per_user_tps_median", "acceptance", "tokens_per_round", "min_avail_gib", "max_temp")}), flush=True)
            if mon.abort or rec["errors"]:
                summary["abort"] = mon.abort or f"{len(rec['errors'])} request errors"; summary["cells"].append(cell)
                json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1); print("ABORT:", summary["abort"]); mon.stop_ev.set(); sys.exit(3)
        m = [p for p in cell["passes"] if not p["warmup"]]
        cell["median_agg_tps"] = med([p["agg_tps"] for p in m]); cell["median_per_user_tps"] = med([p["per_user_tps_median"] for p in m])
        cell["median_acceptance"] = med([p["acceptance"] for p in m]); cell["median_tokens_per_round"] = med([p["tokens_per_round"] for p in m])
        cell["agg_tps_all"] = [p["agg_tps"] for p in m]
        summary["cells"].append(cell)
    _, info1 = spec_stats(a.base); json.dump(info1, open(f"{a.out}/server_info_end.json", "w"), indent=1)
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1); mon.stop_ev.set()
    json.dump([(t, av, g) for t, av, g in mon.rows], open(f"{a.out}/monitor.json", "w"))

if __name__ == "__main__": main()
