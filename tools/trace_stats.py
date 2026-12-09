#!/usr/bin/env python3
"""Per-position acceptance and accept-length statistics from Hibana request traces (`hibana serve --traces DIR` / HIBANA_TRACES;
format in hibana/engine/traces.py). Stdlib only; reads the jsonl files directly.

  python3 trace_stats.py DIR [DIR ...] [--label NAME ...] [--l2 l2_traced.json] [--skip-first N] [--json OUT.json]

Each round record has `a` (drafted tokens accepted), `y` (the drafted tokens), `z` (the target's argmax at each verified row: z[j] is the
target's pick after the draft prefix y[:j], so z[a] is the correction/bonus token; greedy requests only), optionally `rx` (offsets
emitted under a relaxed acceptance rule) and `p1`/`m` (draft confidence, HIBANA_TRACE_CONFIDENCE=1).

Per configuration it reports (all over rounds of requests that have speculation):
  tokens/round          mean of a+1 (the accept length including the correction/bonus token: the quantity the DMTP paper and cards report)
  proposals/round       mean len(y)
  accepted/proposed     sum a / sum len(y)
  q_j                   conditional acceptance at draft position j (0 = T1): rounds that accepted position j / rounds that reached it
                        (reached = proposed at least j+1 tokens and accepted the first j); the product q_0..q_j is the survival to j+1
  S_j                   unconditional share of rounds with a > j among the rounds that proposed >= j+1 tokens
  m_j                   agreement of y[j] with z[j] whatever happened earlier (needs z): how good the draft token is given its own
                        prefix, even after a miss. For DMTP, m_1.. measures the block drafter independent of T1 errors.
  accept-length histogram, relaxed accepts, tokens/round by prompt category when --l2 maps the prompts, requests by finish reason.
Records of non-speculative requests (spec = null) are counted but have no rounds."""
import argparse, collections, glob, gzip, json, os, statistics, sys

FILE_PREFIX, FILE_SUFFIX, VERSIONS = "traces-", ".jsonl", (1, 2, 3, 4)

def iter_records(directory):
    for path in sorted(glob.glob(os.path.join(directory, f"{FILE_PREFIX}*{FILE_SUFFIX}")) + glob.glob(os.path.join(directory, f"{FILE_PREFIX}*{FILE_SUFFIX}.gz"))):
        with (gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")) as handle:
            for raw in handle:
                if not raw.endswith(b"\n"): break          # a trailing partial line is skipped, as hibana's reader does
                try: doc = json.loads(raw)
                except ValueError: continue
                if isinstance(doc, dict) and doc.get("v") in VERSIONS: yield doc

def bench_windows(bench_dir, conc):
    """(t_start, t_end) of the measured passes (not the warm-up) that bench.py wrote for one concurrency (needs its t_start/t_end)."""
    out = []
    for path in sorted(glob.glob(os.path.join(bench_dir, f"c{conc}_pass*.json"))):
        d = json.load(open(path))
        if not d.get("warmup") and d.get("t_start") is not None: out.append((d["t_start"], d["t_end"]))
    return out

def analyse(directory, skip_first=0, categories=None, windows=None):
    """windows: [(t0, t1), ...] epoch seconds; only requests that finished inside one of them are used (the passes of one concurrency)."""
    docs = list(iter_records(directory))[skip_first:]
    if windows is not None: docs = [d for d in docs if any(t0 <= d.get("finish", -1) <= t1 + 0.5 for t0, t1 in windows)]
    rounds = []; per_cat = collections.defaultdict(lambda: [0, 0]); reasons = collections.Counter()
    for d in docs:
        reasons[d.get("reason")] += 1
        spec = d.get("spec")
        if not spec: continue
        cat = categories.get(tuple(d["prompt_ids"])) if categories else None
        for r in spec["rounds"]:
            rounds.append(r)
            if cat: per_cat[cat][0] += r["a"] + 1; per_cat[cat][1] += 1
    kmax = max((len(r["y"]) for r in rounds), default=0)
    out = dict(requests=len(docs), requests_with_rounds=sum(1 for d in docs if d.get("spec")), rounds=len(rounds), reasons=dict(reasons),
               output_tokens=sum(len(d["output_ids"]) for d in docs), prompt_tokens=sum(len(d["prompt_ids"]) for d in docs))
    if not rounds: return out
    out["tokens_per_round"] = sum(r["a"] + 1 for r in rounds) / len(rounds)
    out["proposals_per_round"] = sum(len(r["y"]) for r in rounds) / len(rounds)
    out["accepted_over_proposed"] = sum(r["a"] for r in rounds) / sum(len(r["y"]) for r in rounds)
    out["relaxed_accepts"] = sum(len(r.get("rx") or []) for r in rounds)
    out["accept_length_histogram"] = {str(a): sum(1 for r in rounds if r["a"] == a) for a in range(kmax + 1)}
    pos = []
    for j in range(kmax):
        proposed = [r for r in rounds if len(r["y"]) > j]; reached = [r for r in proposed if r["a"] >= j]
        acc = sum(1 for r in reached if r["a"] > j)
        row = dict(position=j, proposed_rounds=len(proposed), reached=len(reached), accepted=acc,
                   q=acc / len(reached) if reached else None,
                   survival=sum(1 for r in proposed if r["a"] > j) / len(proposed) if proposed else None)
        zs = [r for r in proposed if r.get("z") is not None and len(r["z"]) > j]
        row["match_given_own_prefix"] = sum(1 for r in zs if r["y"][j] == r["z"][j]) / len(zs) if zs else None
        pos.append(row)
    out["positions"] = pos
    if per_cat: out["tokens_per_round_by_category"] = {c: v[0] / v[1] for c, v in sorted(per_cat.items())}
    conf = [r for r in rounds if r.get("p1")]
    if conf: out["rounds_with_confidence"] = len(conf)
    return out

def fmt(x, n=3): return "-" if x is None else f"{x:.{n}f}"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--l2", default=None, help="an l2_run.py output whose prompt ids give each request's category (zh/code/long)")
    ap.add_argument("--skip-first", type=int, default=0, help="ignore the first N records (a warm-up pass)")
    ap.add_argument("--json", default=None); a = ap.parse_args()
    cats = None
    if a.l2:
        cats = {tuple(r["prompt_token_ids"]): r["cat"] for r in json.load(open(a.l2))["runs"]}
    labels = a.label + [os.path.basename(os.path.normpath(d)) for d in a.dirs[len(a.label):]]
    res = {lab: analyse(d, a.skip_first, cats) for lab, d in zip(labels, a.dirs)}
    kmax = max((len(r.get("positions", [])) for r in res.values()), default=0)
    print("| config | requests | rounds | tokens/round | proposals/round | accepted/proposed | relaxed accepts |\n|---|---|---|---|---|---|---|")
    for lab, r in res.items():
        print(f"| {lab} | {r['requests']} | {r['rounds']} | {fmt(r.get('tokens_per_round'), 2)} | {fmt(r.get('proposals_per_round'), 2)} | {fmt(r.get('accepted_over_proposed'))} | {r.get('relaxed_accepts', '-')} |")
    for title, key in (("conditional acceptance q_j (position 0 = T1)", "q"), ("survival S_j", "survival"), ("agreement with the target's pick given the draft's own prefix m_j", "match_given_own_prefix")):
        print(f"\n**{title}**\n\n| config | " + " | ".join(f"j={j}" for j in range(kmax)) + " |\n|---|" + "---|" * kmax)
        for lab, r in res.items():
            vals = {p["position"]: p[key] for p in r.get("positions", [])}
            print(f"| {lab} | " + " | ".join(fmt(vals.get(j)) for j in range(kmax)) + " |")
    for lab, r in res.items():
        if r.get("accept_length_histogram"):
            h = r["accept_length_histogram"]; n = sum(h.values())
            print(f"\n{lab}: accept-length histogram (drafted tokens accepted a=0..): " + ", ".join(f"{k}:{v / n:.3f}" for k, v in h.items()))
        if r.get("tokens_per_round_by_category"): print(f"{lab}: tokens/round by category: " + ", ".join(f"{c} {v:.2f}" for c, v in r["tokens_per_round_by_category"].items()))
    if a.json:
        if os.path.exists(a.json): sys.exit(f"{a.json} exists: raw results are never overwritten")
        json.dump(res, open(a.json, "w"), indent=1)

if __name__ == "__main__":
    main()
