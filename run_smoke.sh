#!/bin/bash
# Smoke (<1 min, CPU): tests + headline-claim verification + structural gate.
# Uses the committed results/ (no regeneration). Do this first.
set -e
cd "$(dirname "$0")"
echo "[1/3] unit tests"             && python3 tests/run_tests.py
echo "[2/3] verify headline claims" && python3 verify_claims.py
echo "[3/3] structural gate"        && python3 check_artifact.py
echo "SMOKE OK"
