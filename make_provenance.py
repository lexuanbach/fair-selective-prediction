#!/usr/bin/env python3
"""Provenance: SHA-256 + size digests of every committed result/table that backs
a table or figure, plus an environment capture. Writes PROVENANCE.json; with
--md, also prints a Markdown digest table for PROVENANCE.md.

Usage:  python make_provenance.py [results] [--md]
A bit-for-bit reproduction yields identical digests.
"""
import hashlib
import json
import os
import platform
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest(), os.path.getsize(path)


def _env():
    mods = {}
    for m in ["numpy", "scipy", "matplotlib", "sklearn", "pandas", "mlx", "torch"]:
        try:
            mods[m] = __import__(m).__version__
        except Exception:
            mods[m] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": mods}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    md = "--md" in sys.argv
    results_dir = os.path.join(HERE, args[0] if args else "results")
    files = sorted(f for f in os.listdir(results_dir)
                   if f.endswith((".json", ".tex")) and not f.startswith("llm_raw"))
    digests = {}
    for f in files:
        if f == "PROVENANCE.json":
            continue
        sha, n = _digest(os.path.join(results_dir, f))
        digests[f] = {"sha256": sha, "bytes": n}
    out = {"environment": _env(), "results_dir": os.path.basename(results_dir),
           "digests": digests}
    with open(os.path.join(results_dir, "PROVENANCE.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {results_dir}/PROVENANCE.json ({len(digests)} files)")
    if md:
        print("\n| Result file | SHA-256 (first 16) | Bytes |")
        print("|---|---|---|")
        for f, d in digests.items():
            print(f"| `{f}` | `{d['sha256'][:16]}…` | {d['bytes']} |")


if __name__ == "__main__":
    main()
