#!/usr/bin/env python3
"""Structural gate: expected files present, tests pass, committed result digests
match PROVENANCE.json, headline claims verify. Prints 'artifact check: pass'."""
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

EXPECTED = [
    "fsp/__init__.py", "fsp/data.py", "fsp/core.py", "fsp/stats.py", "fsp/plots.py",
    "scripts/run_experiments.py", "scripts/run_revision.py",
    "tests/run_tests.py", "requirements.txt",
    "results/results_synth.json", "results/results_adult_sex.json",
    "results/results_adult_race.json", "results/results_adult_sex_race.json",
    "results/results_bank_age.json", "results/validity.json",
    "results/sensitivity.json", "results/table_adult_sex.tex",
    "results/table_adult_race_groups.tex", "results/table_validity.tex",
    "results/deferral.json", "results/lowerbound.json",
    "results/conservatism.json", "results/multiseed.json", "results/table_conservatism.tex",
    "results/shift.json", "results/table_shift.tex",
    "results/german.json", "results/table_german.tex",
    "results/shift_recover.json", "results/table_shift_recover.tex",
    "results/grid_robustness.json", "results/table_grid_robustness.tex", "results/ltt_overhead.json",
]


def check_files():
    missing = [f for f in EXPECTED if not os.path.exists(os.path.join(HERE, f))]
    if missing:
        print("  [FAIL] missing files:", missing); return False
    print(f"  [PASS] {len(EXPECTED)} expected files present"); return True


def run_tests():
    r = subprocess.run([sys.executable, "tests/run_tests.py"], cwd=HERE,
                       capture_output=True, text=True)
    ok = r.returncode == 0
    tail = r.stdout.strip().splitlines()[-1] if r.stdout else ""
    print(f"  [{'PASS' if ok else 'FAIL'}] test suite ({tail})"); return ok


def check_provenance():
    p = os.path.join(HERE, "results", "PROVENANCE.json")
    if not os.path.exists(p):
        print("  [WARN] no PROVENANCE.json (run make_provenance.py)"); return True
    digests = json.load(open(p))["digests"]; bad = []
    for f, d in digests.items():
        fp = os.path.join(HERE, "results", f)
        if not os.path.exists(fp):
            bad.append(f"{f} missing"); continue
        if hashlib.sha256(open(fp, "rb").read()).hexdigest() != d["sha256"]:
            bad.append(f"{f} digest mismatch")
    if bad:
        print("  [FAIL] provenance:", bad[:5]); return False
    print(f"  [PASS] {len(digests)} result digests match PROVENANCE.json"); return True


def run_claims():
    r = subprocess.run([sys.executable, "verify_claims.py"], cwd=HERE,
                       capture_output=True, text=True)
    ok = r.returncode == 0
    last = r.stdout.strip().splitlines()[-1] if r.stdout else ""
    print(f"  [{'PASS' if ok else 'FAIL'}] {last}"); return ok


def main():
    print("== artifact structural gate ==")
    ok = all([check_files(), run_tests(), check_provenance(), run_claims()])
    print("\nartifact check:", "pass" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
