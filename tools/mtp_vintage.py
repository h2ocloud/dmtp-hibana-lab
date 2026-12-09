#!/usr/bin/env python3
"""Which Qwen4-35B-A3B MTP head does a checkpoint carry? (pre-1207, e45bb952 or c93e56b8)

Qwen replaced the `mtp.*` tensors on 2026-12-07 and again on 12-08 without changing names, shapes or offsets, so a header
check cannot tell the versions apart. This tool compares a few SMALL tensors (about 30 MiB per revision):

  fetch    HTTP Range requests for the chosen tensors of each official revision -> DIR/<rev8>/<tensor>.bin + manifest
  local    the same tensors cut out of a local safetensors file (run it where the checkpoint is)  -> DIR/local/...
  compare  relative L2 error, cosine and the share of identical bf16 values of one set against the others -> JSON

The checkpoint may have gone through a Q8_0 round trip (about 0.3% relative error), so the nearer revision, not exact
equality, is the answer unless the bytes match. Only the standard library and numpy are needed.
"""
import argparse, hashlib, json, struct, sys, time, urllib.request
from pathlib import Path

import numpy as np

REPO = "Qwen/Qwen4-35B-A3B"
REVS = {  # full commit ids (HF commits API, public metadata)
    "849378c8": "849378c8db0d4537b7c6731738147378729d8920",  # 2026-12-04, before the MTP update
    "e45bb952": "e45bb9529f2e6c3f4c2c91984926a3e1619f296d",  # 2026-12-07 "Update MTP weights (1207)"
    "c93e56b8": "c93e56b88723044caa5fb44d752795e41f7a0cc8",  # 2026-12-08 "Update MTP weights (1207)"
}
TENSORS = [
    "mtp.fc_hidden.weight",                          # 8 MiB
    "mtp.layers.0.mlp.shared_expert.down_proj.weight",  # 2 MiB
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight",
]


def url(rev, name): return f"https://huggingface.co/{REPO}/resolve/{rev}/{name}"


def get(rev, name, a=None, b=None):
    headers = {} if a is None else {"Range": f"bytes={a}-{b}"}
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url(rev, name), headers=headers), timeout=120) as r:
                data = r.read()
            if a is not None and len(data) != b - a + 1:
                raise IOError(f"short read {len(data)} != {b - a + 1}")
            return data
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))


def remote_header(rev, shard):
    n = struct.unpack("<Q", get(rev, shard, 0, 7))[0]
    return json.loads(get(rev, shard, 8, 8 + n - 1)), 8 + n


def save(out, name, data, meta, manifest):
    (out / f"{name}.bin").write_bytes(data)
    manifest[name] = dict(meta, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def cmd_fetch(a):
    total = 0
    for short in a.revs:
        rev = REVS[short]
        wm = json.loads(get(rev, "model.safetensors.index.json"))["weight_map"]
        out = Path(a.out) / short
        out.mkdir(parents=True, exist_ok=True)
        manifest, headers = {}, {}
        for name in TENSORS:
            shard = wm[name]
            if shard not in headers:
                headers[shard] = remote_header(rev, shard)
            hd, base = headers[shard]
            lo, hi = hd[name]["data_offsets"]
            data = get(rev, shard, base + lo, base + hi - 1)
            total += len(data)
            save(out, name, data, {"dtype": hd[name]["dtype"], "shape": hd[name]["shape"], "shard": shard,
                                   "offsets": [lo, hi], "revision": rev}, manifest)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
        print(f"{short}: {len(TENSORS)} tensors", file=sys.stderr)
    print(f"fetched {total / 2**20:.1f} MiB", file=sys.stderr)


def cmd_local(a):
    out = Path(a.out) / "local"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with open(a.safetensors, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hd = json.loads(f.read(n))
        base = 8 + n
        for name in TENSORS:
            lo, hi = hd[name]["data_offsets"]
            f.seek(base + lo)
            save(out, name, f.read(hi - lo), {"dtype": hd[name]["dtype"], "shape": hd[name]["shape"]}, manifest)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


def bf16(path):
    raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint16)
    return raw, (raw.astype(np.uint32) << 16).view(np.float32)


def cmd_compare(a):
    root = Path(a.dir)
    sets = [p.name for p in sorted(root.iterdir()) if p.is_dir()]
    ref = a.ref
    rows = {}
    for name in TENSORS:
        raw_r, x = bf16(root / ref / f"{name}.bin")
        for s in sets:
            if s == ref:
                continue
            raw_s, y = bf16(root / s / f"{name}.bin")
            d = x - y
            denom = float(np.linalg.norm(y)) or 1.0
            rows.setdefault(name, {})[s] = {
                "rel_l2": float(np.linalg.norm(d)) / denom,
                "cosine": float(np.dot(x.ravel(), y.ravel()) / ((np.linalg.norm(x) * np.linalg.norm(y)) or 1.0)),
                "identical_values": float((raw_r == raw_s).mean()),
                "max_abs": float(np.abs(d).max()),
                "n": int(x.size),
            }
    nearest = {}
    for name, r in rows.items():
        nearest[name] = min(r, key=lambda s: r[s]["rel_l2"])
    result = {"reference": ref, "sets": sets, "per_tensor": rows, "nearest_by_rel_l2": nearest}
    Path(a.json).write_text(json.dumps(result, indent=1))
    for name, r in rows.items():
        print(name)
        for s, v in r.items():
            print(f"   vs {s}: rel_l2={v['rel_l2']:.5f} cos={v['cosine']:.6f} identical={v['identical_values']:.4f}")
        print(f"   nearest: {nearest[name]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--out", required=True); f.add_argument("--revs", nargs="+", default=list(REVS), choices=list(REVS))
    l = sub.add_parser("local"); l.add_argument("--safetensors", required=True); l.add_argument("--out", required=True)
    c = sub.add_parser("compare"); c.add_argument("--dir", required=True); c.add_argument("--ref", default="local"); c.add_argument("--json", required=True)
    a = ap.parse_args()
    {"fetch": cmd_fetch, "local": cmd_local, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
