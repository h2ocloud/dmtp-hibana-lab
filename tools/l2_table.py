#!/usr/bin/env python3
"""Markdown summary of one L2 raw tree: python3 l2_table.py RAW/w1 -> table of every profile/config (repeatability, identity vs C3,
first-divergence statistics, speculative stats, informal single-request speed of the 2nd repetition, load time, persistent drafter memory)."""
import json, os, re, statistics, sys
raw = sys.argv[1]
def fd(a, b):
    n = min(len(a), len(b)); return next((i for i in range(n) if a[i] != b[i]), None if len(a) == len(b) else n)
rows = []
for prof in ("exact", "fast"):
    ref = None
    for cfg in ("C3", "C0", "C1", "D1"):
        p = os.path.join(raw, prof, cfg, "l2.json")
        if not os.path.exists(p): continue
        d = json.load(open(p)); by = {}
        for r in d["runs"]: by.setdefault(r["id"], {})[r["rep"]] = r
        if cfg == "C3": ref = by
        rep = sum(by[i][0]["token_ids"] == by[i][1]["token_ids"] for i in by)
        ident, firsts = "-", []
        if cfg != "C3":
            f = [fd(by[i][0]["token_ids"], ref[i][0]["token_ids"]) for i in by]
            ident = f"{sum(v is None for v in f)}/16"; firsts = [256 if v is None else v for v in f]
        s = d["server_info_end"].get("spec_stats") or {}
        sp = [len(r["token_ids"]) / r["seconds"] for r in d["runs"] if r["rep"] == 1 and r["cat"] in ("zh", "code")]
        zh = [len(r["token_ids"]) / r["seconds"] for r in d["runs"] if r["rep"] == 1 and r["cat"] == "zh"]
        code = [len(r["token_ids"]) / r["seconds"] for r in d["runs"] if r["rep"] == 1 and r["cat"] == "code"]
        log = open(os.path.join(raw, prof, cfg, "server.log"), errors="replace").read()
        m = re.search(r"proposer: (\w+), persistent ([\d.]+) GiB", log)
        load = open(os.path.join(raw, prof, cfg, "load_seconds.txt")).read().strip()
        rows.append((prof, cfg, f"{rep}/16", ident, "-" if not firsts else f"{statistics.median(firsts):.1f}",
                     "-" if not firsts else sum(v <= 1 for v in firsts), s.get("verify_depths", "-"),
                     "-" if not s else f"{s['tokens_per_round']:.2f}", "-" if not s else f"{s['accept_rate']:.3f}", "-" if not s else f"{s['round_ms']:.1f}",
                     f"{statistics.median(zh):.0f}", f"{statistics.median(code):.0f}", load, m.group(2) if m else "-"))
print("| profile | cfg | repeatable (rep0=rep1) | identical to C3 | median first-diff token | diverge at token <=1 | verify depth | tokens/round | accepted/proposed | round ms | zh tok/s (median) | code tok/s (median) | load s | drafter persistent GiB |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows: print("| " + " | ".join(str(x) for x in r) + " |")
