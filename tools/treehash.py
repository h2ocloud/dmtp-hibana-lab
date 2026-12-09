"""treehash.py ROOT DIR...: sha256 over (relative path, content) of every .py/.sh file under the DIRs (sorted); identical trees give identical hashes."""
import hashlib, os, sys
root = sys.argv[1]; h = hashlib.sha256()
for d in sys.argv[2:]:
    for dp, dn, fn in os.walk(os.path.join(root, d)):
        dn[:] = sorted(x for x in dn if x not in ("__pycache__", ".venv", ".git", ".pytest_cache"))
        for f in sorted(fn):
            if f.endswith((".py", ".sh", ".md", ".toml")):
                p = os.path.join(dp, f); h.update(os.path.relpath(p, root).encode() + b"\0" + open(p, "rb").read() + b"\0")
print(h.hexdigest())
