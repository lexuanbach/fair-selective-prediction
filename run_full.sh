#!/bin/bash
# Full reproduction (CPU only, ~8-12 min). Regenerates every committed result.
# run_revision.py runs LAST and is authoritative for validity (R=500 + CI),
# multi-seed, and conservatism (it overwrites validity.json / table_validity.tex).
set -e
cd "$(dirname "$0")"
echo "== datasets + per-group + sensitivity (Tables 1-8) =="
python3 scripts/run_experiments.py --validity-R 50
echo "== multi-seed + conservatism + validity@R=500 (authoritative) =="
python3 scripts/run_revision.py
echo "== TikZ figure data (manuscript draws figures natively in pgfplots) =="
python3 scripts/make_tikz_data.py
echo "== provenance digests + claim verification =="
python3 make_provenance.py results
python3 verify_claims.py
echo "FULL OK"
