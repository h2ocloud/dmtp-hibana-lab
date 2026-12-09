#!/usr/bin/env python3
"""Pull ONLY the 31 `mtp.*` tensors (1,717,249,536 bytes = 1.599 GiB, BF16) out of Qwen/Qwen4-35B-A3B's shards
31-33 with HTTP Range requests and write them as one safetensors file; optionally build a test snapshot directory
that reuses the production snapshot by symlink and points `mtp.*` at the new file.

Default is --dry-run: it reads only safetensors headers (~160 KB) and prints what it WOULD fetch. Nothing is
downloaded until you pass --go. (Header/dry-run path and --go against local fake shards were tested before use; the snapshot builder leaves out a
production shard that holds only mtp.* so that one directory scan sees one head.)

  python3 extract_mtp.py --repo Qwen/Qwen4-35B-A3B --rev <40-hex commit> --out OUT_DIR            # dry run
  python3 extract_mtp.py --repo Qwen/Qwen4-35B-A3B --rev <40-hex commit> --out OUT_DIR --go        # download 1.6 GiB
  python3 extract_mtp.py ... --go --prod-snap PROD_SNAP --snap-out CACHE/models--X/snapshots/REV    # + build snapshot
"""
import argparse, hashlib, json, os, struct, sys, urllib.request, time
from pathlib import Path

NEW_NAME = "model-mtp1207.safetensors"

def url_of(repo, rev, name): return f"https://huggingface.co/{repo}/resolve/{rev}/{name}"

class Remote:
    def __init__(self, repo, rev): self.repo, self.rev = repo, rev
    def range(self, name, a, b):  # inclusive a..b
        for attempt in range(5):
            try:
                req = urllib.request.Request(url_of(self.repo, self.rev, name), headers={"Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != b - a + 1: raise IOError(f"short read {len(data)} != {b-a+1}")
                return data
            except Exception as e:
                if attempt == 4: raise
                time.sleep(2 * (attempt + 1))
    def json(self, name):
        with urllib.request.urlopen(url_of(self.repo, self.rev, name), timeout=120) as r: return json.load(r)

class Local:
    def __init__(self, d): self.d = Path(d)
    def range(self, name, a, b):
        with open(self.d / name, "rb") as f: f.seek(a); return f.read(b - a + 1)
    def json(self, name): return json.loads((self.d / name).read_text())

def header(src, name):
    n = struct.unpack("<Q", src.range(name, 0, 7))[0]
    return json.loads(src.range(name, 8, 8 + n - 1)), 8 + n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--rev", required=True, help="40-hex commit; must be >= e45bb952 (12/7 MTP update). Pin it; do not use 'main'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--local-dir", help="read shards from a local dir instead of HF (testing)")
    ap.add_argument("--prod-snap", help="production snapshot dir (read only; its files are symlinked, never modified)")
    ap.add_argument("--allow-layout-change", action="store_true", help="testing only: skip the 31-tensor/1717249536-byte check")
    ap.add_argument("--snap-out", help="new snapshot dir to create (symlinks + patched index + new mtp shard)")
    a = ap.parse_args()
    src = Local(a.local_dir) if a.local_dir else Remote(a.repo, a.rev)
    wm = src.json("model.safetensors.index.json")["weight_map"]
    mt = {k: v for k, v in wm.items() if k.startswith("mtp.")}
    plan = []  # (tensor, shard, start, end_excl, dtype, shape)
    for shard in sorted(set(mt.values())):
        h, base = header(src, shard)
        for k in sorted(k for k in mt if mt[k] == shard):
            m = h[k]; s, e = m["data_offsets"]
            plan.append((k, shard, base + s, base + e, m["dtype"], m["shape"]))
    total = sum(p[3] - p[2] for p in plan)
    print(f"{len(plan)} mtp tensors in {sorted(set(mt.values()))}; {total} bytes = {total/2**30:.3f} GiB")
    if len(plan) != 31 or total != 1717249536:
        print("WARNING: expected 31 tensors / 1717249536 bytes (from the 2026-12-09 header read); layout changed -> stop and ask"); 
        if a.go and not a.allow_layout_change: sys.exit(2)
    if not a.go:
        for p in plan: print(f"  {p[0]:75s} {p[4]} {p[5]} {p[3]-p[2]:>12d} B  {p[1]} [{p[2]}:{p[3]}]")
        print("DRY RUN: nothing downloaded. Re-run with --go to fetch."); return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dst = out / NEW_NAME
    meta, off = {}, 0
    for k, shard, s, e, dt, shp in sorted(plan):
        meta[k] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + (e - s)]}; off += e - s
    hdr = json.dumps({"__metadata__": {"format": "pt", "source": f"{a.repo}@{a.rev}", "note": "mtp.* only"}, **meta}, separators=(",", ":")).encode()
    hdr += b" " * ((8 - len(hdr) % 8) % 8)
    tmp = dst.with_suffix(".partial"); sha = hashlib.sha256()
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr))); f.write(hdr)
        for k, shard, s, e, dt, shp in sorted(plan):
            pos = s
            while pos < e:
                end = min(pos + 64 * 2**20, e)
                chunk = src.range(shard, pos, end - 1); f.write(chunk); sha.update(chunk); pos = end
            print("ok", k, e - s, flush=True)
    os.replace(tmp, dst)
    (out / (NEW_NAME + ".sha256")).write_text(f"{sha.hexdigest()}  {NEW_NAME}   (sha256 of the tensor bytes only, not the header)\nsource {a.repo}@{a.rev}\n")
    print("wrote", dst, dst.stat().st_size, "bytes; tensor-bytes sha256", sha.hexdigest())
    if a.prod_snap and a.snap_out:
        prod, so = Path(a.prod_snap), Path(a.snap_out)
        if so.exists(): sys.exit(f"{so} exists; refusing to overwrite")
        so.mkdir(parents=True)
        idx = json.loads((prod / "model.safetensors.index.json").read_text())
        old_mtp = [k for k in idx["weight_map"] if k.startswith("mtp.")]
        # a production shard that holds only mtp.* is left out of the test snapshot: the index no longer points at it,
        # and a directory scan (the memory budget globs *.safetensors) would count both heads
        drop = {f for f in {idx["weight_map"][k] for k in old_mtp}
                if all(k.startswith("mtp.") for k, v in idx["weight_map"].items() if v == f)}
        for p in prod.iterdir():
            if p.name == "model.safetensors.index.json" or p.name in drop: continue
            os.symlink(p.resolve(), so / p.name)
        missing = sorted(set(old_mtp) ^ set(mt))
        if missing: sys.exit(f"mtp tensor name mismatch between production index and source: {missing[:5]} ...")
        for k in mt: idx["weight_map"][k] = NEW_NAME
        (so / "model.safetensors.index.json").write_text(json.dumps(idx))
        os.symlink(dst.resolve(), so / NEW_NAME)
        print("built test snapshot", so, "(production snapshot untouched)")

if __name__ == "__main__": main()
