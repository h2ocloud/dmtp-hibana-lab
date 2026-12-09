#!/usr/bin/env python3
"""Markdown tables from a W3 raw tree (MTP draft-depth scan, DECISIONS-P5). Stdlib only.
  python3 w3_table.py RAW [--window-log RAW/window.log] [--json OUT.json]
RAW/fast/<cell>/{bench_c1,bench_c4,bench_c8,bench_extra_cN}/cN_passK.json, server_info_ready.json, server_info_end.json, load_seconds.txt,
server.log; RAW/traces/<cell>/traces-*.jsonl (requests are split by pass with the t_start/t_end that bench.py records).
Decode speed is the final metric: per cell and concurrency the median aggregate tok/s over the measured passes (pass 0 is the warm-up; a
third measured pass is added when the first two differ by more than 5 %), cross-checked with the pooled per-request decode tok/s p50.
Rule (PLAN 9 / DECISIONS-P5, fixed before measuring), on the ratio of the median aggregate tok/s: 'A faster than B' only if A/B >= 1.05 at c1
and >= 1.03 at c4; 'slower' if both ratios are below 0.95; 'flat' if both are within 0.95..1.05; anything else is 'no claim'. c8 is reported, not
part of the rule. The same rule applied to the per-request decode tok/s p50 is printed beside it as a cross-check (it weights every request
equally, so it differs from the aggregate when speeds differ a lot between prompts)."""
import argparse, glob, json, os, re, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_stats

ORDER = ["C0", "C0b", "M-auto", "M-n2", "M-n3", "M-n4"]
CONCS = (1, 4, 8)
fmt = lambda v, n=1: "-" if v is None else f"{v:.{n}f}"

def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs: return None
    k = (len(xs) - 1) * q; f = int(k); c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)

def measured(cell_dir, conc):
    out = []
    for sub in (f"bench_c{conc}", f"bench_extra_c{conc}"):
        for p in sorted(glob.glob(f"{cell_dir}/{sub}/c{conc}_pass*.json")):
            d = json.load(open(p))
            if not d.get("warmup"): out.append(d)
    return out

def classify(r):
    """r = [c1 ratio, c4 ratio]."""
    if None in r: return "-"
    if r[0] >= 1.05 and r[1] >= 1.03: return "faster"
    if r[0] < 0.95 and r[1] < 0.95: return "slower"
    if 0.95 <= r[0] <= 1.05 and 0.95 <= r[1] <= 1.05: return "flat"
    return "no claim"

def ratios(m, a, b): return [m[(a, c)] / m[(b, c)] if (a, c) in m and (b, c) in m and m[(b, c)] else None for c in (1, 4)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("raw"); ap.add_argument("--window-log", default=None); ap.add_argument("--json", default=None)
    a = ap.parse_args(); raw = a.raw
    wl_path = a.window_log or os.path.join(raw, "window.log")
    wlog = open(wl_path, errors="replace").read() if os.path.exists(wl_path) else ""
    cells = {}
    for d in sorted(glob.glob(os.path.join(raw, "fast", "*"))):
        name = os.path.basename(d)
        if re.search(r"\.\d{6}$", name) or not os.path.isdir(d): continue
        cells[name] = d
    names = sorted(cells, key=lambda n: ORDER.index(n) if n in ORDER else 99)
    out = {}; agg = {}; p50 = {}; rows = []
    for n in names:
        for c in CONCS:
            ps = measured(cells[n], c)
            if not ps: continue
            tps = [p["agg_tps"] for p in ps]; med = statistics.median(tps); agg[(n, c)] = med
            per = [r["decode_tps"] for p in ps for r in p["results"] if r.get("decode_tps")]
            p50[(n, c)] = pct(per, .5)
            ttft = [r["ttft_s"] for p in ps for r in p["results"] if r.get("ttft_s") is not None and r.get("cat") != "long"]
            spread = (max(tps) - min(tps)) / max(tps) * 100 if len(tps) > 1 else 0
            errs = sum(len(p.get("errors") or []) for p in ps)
            mins = [p["min_avail_gib"] for p in ps if p.get("min_avail_gib") is not None]; mx = [p["max_temp"] for p in ps if p.get("max_temp") is not None]
            rows.append(f"| {n} | c{c} | {len(ps)} | **{fmt(med)}** | {'/'.join(fmt(x) for x in tps)} ({spread:.1f} %) | {fmt(pct(per, .5))} | {fmt(pct(per, .95))} | "
                        f"{fmt(pct(ttft, .5), 2)} | {fmt(pct(ttft, .95), 2)} | {fmt(min(mins) if mins else None)} | {fmt(max(mx) if mx else None, 0)} | {errs} |")
            out[f"{n}/c{c}"] = dict(passes=len(ps), agg_tps_median=med, agg_tps_all=tps, per_request_p50=p50[(n, c)], per_request_p95=pct(per, .95),
                                    ttft_p50=pct(ttft, .5), ttft_p95=pct(ttft, .95))
    print("### Decode speed (tok/s); prompts: zh 8 + code 6 (long 8k/32k not run), greedy, thinking off, 512 tokens\n")
    print("| cell | conc | measured passes | median aggregate tok/s | per-pass (spread) | per-request decode p50 | p95 | TTFT p50 s | TTFT p95 s | min MemAvail GiB | max GPU C | errors |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|"); print("\n".join(rows))

    print("\n### Per-request decode tok/s by prompt category (median over the measured passes' requests)\n")
    print("| cell | conc | zh p50 | code p50 |\n|---|---|---|---|")
    for n in names:
        for c in CONCS:
            ps = measured(cells[n], c)
            if not ps: continue
            cat = {k: pct([r["decode_tps"] for p in ps for r in p["results"] if r.get("decode_tps") and r.get("cat") == k], .5) for k in ("zh", "code")}
            print(f"| {n} | c{c} | {fmt(cat['zh'])} | {fmt(cat['code'])} |"); out[f"{n}/c{c}"].update(zh_p50=cat["zh"], code_p50=cat["code"])
    print("\n### Speculation per engine round (summed over the requests in the batch; explanatory; verify widths differ between cells; per-request values are in the trace table)\n")
    print("| cell | conc | emitted tokens/round | proposals/round | accepted/proposed | engine rounds | |\n|---|---|---|---|---|---|---|")
    for n in names:
        for c in CONCS:
            ps = measured(cells[n], c)
            d = {k: sum((p.get("spec_delta") or {}).get(k, 0) for p in ps) for k in ("rounds", "proposed", "accepted", "emitted")}
            if d["rounds"]: print(f"| {n} | c{c} | {d['emitted'] / d['rounds']:.2f} | {d['proposed'] / d['rounds']:.2f} | {d['accepted'] / d['proposed']:.3f} | {d['rounds']} | |")
    print("\n| cell | round ms (whole cell, from the server) | tokens/round (whole cell) |\n|---|---|---|")
    for n in names:
        p = os.path.join(cells[n], "server_info_end.json")
        if os.path.exists(p):
            s = (json.load(open(p)).get("spec_stats") or {}); print(f"| {n} | {fmt(s.get('round_ms'))} | {fmt(s.get('tokens_per_round'), 2)} |")

    print("\n### Ratios of median aggregate tok/s (row / column cell) and the rule verdict (faster: c1 >= 1.05 and c4 >= 1.03; slower: both < 0.95; flat: both in 0.95..1.05); p50 = per-request cross-check\n")
    print("| A | B | c1 agg | c4 agg | c8 agg | verdict (rule, aggregate) | c1 p50 | c4 p50 | p50 cross-check |\n|---|---|---|---|---|---|---|---|---|")
    pairs = [(x, "C0") for x in names if x.startswith("M-")] + [(x, "M-auto") for x in names if x.startswith("M-n")]
    if "C0b" in names and "C0" in names: pairs.append(("C0b", "C0"))
    # the best fixed depth against each other fixed depth
    fixed = [x for x in names if x.startswith("M-n")]
    pairs += [(x, y) for i, x in enumerate(fixed) for y in fixed[:i]]
    for x, y in pairs:
        ra, rp = ratios(agg, x, y), ratios(p50, x, y); v, vp = classify(ra), classify(rp)
        r8 = agg[(x, 8)] / agg[(y, 8)] if (x, 8) in agg and (y, 8) in agg else None
        print(f"| {x} | {y} | {fmt(ra[0], 3)} | {fmt(ra[1], 3)} | {fmt(r8, 3)} | **{v}** | {fmt(rp[0], 3)} | {fmt(rp[1], 3)} | {vp}{'' if vp == v else ' (differs)'} |")
        out[f"{x}_vs_{y}"] = dict(agg=ra, c8=r8, p50=rp, verdict=v, verdict_p50=vp)

    print("\n### Per-position acceptance from the request traces (measured passes only; q_j = accepted at position j / rounds that reached it; position 0 = T1)\n")
    trace_res = {}
    for n in names:
        td = os.path.join(raw, "traces", n)
        if not os.path.isdir(td) or not glob.glob(os.path.join(td, "traces-*.jsonl*")): continue
        for c in CONCS:
            wins = []
            for sub in (f"bench_c{c}", f"bench_extra_c{c}"): wins += trace_stats.bench_windows(os.path.join(cells[n], sub), c)
            if not wins: continue
            r = trace_stats.analyse(td, 0, None, windows=wins); trace_res[(n, c)] = r; out[f"{n}/c{c}/traces"] = r
    kmax = max((len(r.get("positions", [])) for r in trace_res.values()), default=0)
    if kmax:
        print("| cell | conc | requests | rounds | tokens/round | proposals/round | " + " | ".join(f"q{j}" for j in range(kmax)) + " |\n|---|---|---|---|---|---|" + "---|" * kmax)
        for (n, c), r in sorted(trace_res.items(), key=lambda kv: (names.index(kv[0][0]), kv[0][1])):
            q = {p["position"]: p["q"] for p in r.get("positions", [])}
            print(f"| {n} | c{c} | {r['requests']} | {r['rounds']} | {fmt(r.get('tokens_per_round'), 2)} | {fmt(r.get('proposals_per_round'), 2)} | " + " | ".join(fmt(q.get(j), 3) for j in range(kmax)) + " |")
        print("\nSurvival S_j (share of rounds that proposed >= j+1 tokens and accepted more than j; position j is accepted only if all before it are):\n")
        print("| cell | conc | " + " | ".join(f"S{j}" for j in range(kmax)) + " |\n|---|---|" + "---|" * kmax)
        for (n, c), r in sorted(trace_res.items(), key=lambda kv: (names.index(kv[0][0]), kv[0][1])):
            s = {p["position"]: p["survival"] for p in r.get("positions", [])}
            print(f"| {n} | c{c} | " + " | ".join(fmt(s.get(j), 3) for j in range(kmax)) + " |")
    else:
        print("(no traces found)")

    print("\n### Memory and start (per cell)\n")
    print("| cell | load s | persistent GiB (proposer + verify) | ledger proposer_and_verify GiB | MemAvailable before start | MemAvailable when healthy | GPU C when healthy |\n|---|---|---|---|---|---|---|")
    for n in names:
        d = cells[n]; lp = os.path.join(d, "server.log"); log = open(lp, errors="replace").read() if os.path.exists(lp) else ""
        m = re.search(r"proposer: (\w+), persistent ([\d.]+) GiB", log)
        ls = open(os.path.join(d, "load_seconds.txt")).read().strip() if os.path.exists(os.path.join(d, "load_seconds.txt")) else "-"
        led = None
        if os.path.exists(os.path.join(d, "server_info_ready.json")): led = (json.load(open(os.path.join(d, "server_info_ready.json"))).get("ledger_gib") or {}).get("proposer_and_verify")
        seq = {s[0]: s for s in re.findall(r"inst_up \S+/fast:.*?/traces/([\w-]+).*?memavail=([\d.]+) gpu=(\d+)\n(?:.*\n)*?.*?healthy after \d+s; memavail=([\d.]+) gpu=(\d+)", wlog)}
        row = seq.get(n)
        print(f"| {n} | {ls} | {m.group(2) if m else '-'} | {fmt(led, 2)} | {row[1] if row else '-'} | {row[3] if row else '-'} | {row[4] if row else '-'} |")
    if a.json:
        if os.path.exists(a.json): sys.exit(f"{a.json} exists: raw results are never overwritten")
        json.dump(out, open(a.json, "w"), indent=1)

if __name__ == "__main__":
    main()
