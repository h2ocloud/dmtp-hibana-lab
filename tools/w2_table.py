#!/usr/bin/env python3
"""Markdown tables from a W2 raw tree (RAW/fast/<cell>/bench/*.json, extra passes in bench_extra_c<N>/, server.log, window.log).
  python3 w2_table.py RAW [--window-log RAW/window.log]
Decode speed is the final metric (DECISIONS-P3 6): per cell and concurrency the median aggregate tok/s over the measured passes
(pass 0 is the warm-up; a third measured pass is added when the first two differ by more than 5 %), the per-request decode tok/s p50/p95
pooled over the measured passes, TTFT (short prompts, and the long ones), lowest MemAvailable and highest GPU temperature during the passes.
Tokens/round, accepted/proposed and round ms are explanatory only (verify widths and denominators differ between configurations).
Then the ratios against C0 with the rule fixed before measuring (PLAN 9): 'DMTP faster than DFlash2' only if D1/C0 >= 1.05 at c1 and >= 1.03 at c4."""
import glob, json, os, re, statistics, sys

raw = sys.argv[1]
wlog = open(os.path.join(raw, "window.log"), errors="replace").read() if os.path.exists(os.path.join(raw, "window.log")) else ""
ORDER = ["C3", "C0", "C0bf", "C0b", "C1", "C2", "D1", "D2"]

def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs: return None
    k = (len(xs) - 1) * q; f = int(k); c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)

def passes(cell_dir, conc):
    out = []
    for p in sorted(glob.glob(f"{cell_dir}/bench/c{conc}_pass*.json")):
        d = json.load(open(p))
        if not d.get("warmup"): out.append(d)
    for p in sorted(glob.glob(f"{cell_dir}/bench_extra_c{conc}/c{conc}_pass*.json")):
        d = json.load(open(p))
        if d.get("pass_idx", 0) >= 1: out.append(d)     # the extra run's own warm-up is not counted
    return out

cells = {}
for d in sorted(glob.glob(os.path.join(raw, "fast", "*"))):
    name = os.path.basename(d)
    if re.search(r"\.\d{6}$", name) or not os.path.isdir(os.path.join(d, "bench")): continue
    cells[name] = d
rows, spec_rows, agg, p50 = [], [], {}, {}
fmt = lambda v, n=1: "-" if v is None else f"{v:.{n}f}"
for name in sorted(cells, key=lambda n: ORDER.index(n) if n in ORDER else 99):
    d = cells[name]
    for conc in (1, 4, 8):
        ps = passes(d, conc)
        if not ps: continue
        tps = [p["agg_tps"] for p in ps]; med = statistics.median(tps)
        agg[(name, conc)] = med
        per = [r["decode_tps"] for p in ps for r in p["results"] if r.get("decode_tps")]
        p50[(name, conc)] = pct(per, .5)
        ttft = [r["ttft_s"] for p in ps for r in p["results"] if r.get("ttft_s") is not None and r.get("cat") != "long"]
        ttl = [r["ttft_s"] for p in ps for r in p["results"] if r.get("ttft_s") is not None and r.get("cat") == "long"]
        spread = (max(tps) - min(tps)) / max(tps) * 100 if len(tps) > 1 else 0
        rows.append(f"| {name} | c{conc} | {len(ps)} | {fmt(med)} | {'/'.join(fmt(x) for x in tps)} ({spread:.1f} %) | {fmt(pct(per, .5))} | {fmt(pct(per, .95))} | {fmt(pct(ttft, .5), 2)} | {fmt(pct(ttft, .95), 2)} | {fmt(statistics.median(ttl), 1) if ttl else '-'} | "
                    f"{fmt(min(p['min_avail_gib'] for p in ps if p.get('min_avail_gib') is not None))} | {fmt(max(p['max_temp'] for p in ps if p.get('max_temp') is not None), 0)} |")
        tpr = [p["tokens_per_round"] for p in ps if p.get("tokens_per_round")]; acc = [p["acceptance"] for p in ps if p.get("acceptance")]
        spec_rows.append(f"| {name} | c{conc} | {fmt(statistics.median(tpr), 2) if tpr else '-'} | {fmt(statistics.median(acc), 3) if acc else '-'} |")
print("### Decode speed (tok/s)\n")
print("| cell | conc | measured passes | median aggregate tok/s | per-pass | per-request p50 | per-request p95 | TTFT p50 s (short) | TTFT p95 s | TTFT long s | min MemAvail GiB | max GPU C |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|"); print("\n".join(rows))
print("\n### Explanatory only (not comparable across configurations: verify widths and denominators differ)\n")
print("| cell | conc | tokens/round | accepted/proposed |\n|---|---|---|---|"); print("\n".join(spec_rows))
print("\n### Memory and start (per cell)\n")
print("| cell | load s | persistent GiB (proposer + verify) | MemAvailable before start | MemAvailable when healthy | GPU C when healthy |\n|---|---|---|---|---|---|")
for name in sorted(cells, key=lambda n: ORDER.index(n) if n in ORDER else 99):
    d = cells[name]; log = open(os.path.join(d, "server.log"), errors="replace").read() if os.path.exists(os.path.join(d, "server.log")) else ""
    m = re.search(r"proposer: (\w+), persistent ([\d.]+) GiB", log)
    ls = open(os.path.join(d, "load_seconds.txt")).read().strip() if os.path.exists(os.path.join(d, "load_seconds.txt")) else "-"
    seq = re.findall(r"inst_up (\S+?)/fast:.*?memavail=([\d.]+) gpu=(\d+)\n(?:.*\n)*?.*?healthy after \d+s; memavail=([\d.]+) gpu=(\d+)", wlog)
    row = next((s for s in seq if s[0] == name), None)
    print(f"| {name} | {ls} | {m.group(2) if m else '-'} | {row[1] if row else '-'} | {row[3] if row else '-'} | {row[4] if row else '-'} |")
print("\n### Ratios against C0 (DFlash2, fast profile default FP8 draft); decision rule fixed in PLAN 9\n")
print("| cell | c1 | c4 | c8 |\n|---|---|---|---|")
for name in sorted(cells, key=lambda n: ORDER.index(n) if n in ORDER else 99):
    if name == "C0": continue
    r = [("-" if (("C0", c) not in agg or (name, c) not in agg) else f"{agg[(name, c)] / agg[('C0', c)]:.3f}") for c in (1, 4, 8)]
    print(f"| {name} / C0 | " + " | ".join(r) + " |")
for ref in ("C0bf",):
    if ("D1", 1) in agg and (ref, 1) in agg:
        print(f"| D1 / {ref} | " + " | ".join("-" if (("D1", c) not in agg or (ref, c) not in agg) else f"{agg[('D1', c)] / agg[(ref, c)]:.3f}" for c in (1, 4, 8)) + " |")
if all(k in agg for k in (("D1", 1), ("C0", 1), ("D1", 4), ("C0", 4))):
    ra = [agg[("D1", c)] / agg[("C0", c)] for c in (1, 4)]; rp = [p50[("D1", c)] / p50[("C0", c)] for c in (1, 4)]
    ok = lambda r: r[0] >= 1.05 and r[1] >= 1.03
    slow = lambda r: r[0] < 0.95 or r[1] < 0.95
    verdict = ("**DMTP faster than DFlash2 may be written** (both measures meet the rule)" if ok(ra) and ok(rp) else
               "**inconsistent between the two measures: do not claim a winner**" if ok(ra) != ok(rp) else
               "**slower than C0 (a ratio below 0.95)**" if slow(ra) and slow(rp) else "**not faster by the rule (flat or mixed): do not write 'D1 faster than C0'**")
    print(f"\nRule (PLAN 9, fixed before the window; primary = median aggregate tok/s, cross-check = per-request decode tok/s p50): "
          f"D1/C0 aggregate c1 {ra[0]:.3f} (>= 1.05?), c4 {ra[1]:.3f} (>= 1.03?); per-request p50 c1 {rp[0]:.3f}, c4 {rp[1]:.3f} -> {verdict}")
if ("C0", 1) in agg and ("C0b", 1) in agg:
    print(f"\nC0 drift (C0b/C0, same configuration measured later in the window): c1 {agg[('C0b', 1)] / agg[('C0', 1)]:.3f}, c4 {agg.get(('C0b', 4), 0) / agg[('C0', 4)]:.3f}" if ("C0", 4) in agg else "")
