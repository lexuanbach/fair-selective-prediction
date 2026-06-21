# REPRODUCE — Fairness-Constrained Selective Prediction

One-command reproduction of every table/figure. **CPU-only**, ~6–8 min total.
Python **3.10+**. No GPU, no API.

## Setup (one-time)
```bash
cd artifact
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
python check_artifact.py        # structural gate -> "artifact check: pass"
```

## Smoke (<1 min — do this first)
```bash
bash run_smoke.sh    # tests + headline-claim verification + structural gate
# expect: 9/9 tests; 18/18 headline claims; digests match; "SMOKE OK"
```

## Full reproduction
`bash run_full.sh` is the single canonical command. It regenerates **every** table
and figure, then verifies provenance and claims:

```bash
bash run_full.sh    # full reproduction; expect "artifact check: pass" and 18/18 claims
```

Stages inside `run_full.sh`, in order:

| Stage | Command | Output |
|---|---|---|
| Base datasets | `scripts/run_experiments.py` | `results/results_*.json`, dataset + per-group + sensitivity tables, figures |
| Revision / theory / stress tests (authoritative) | `scripts/run_revision.py` | `validity.json` (R=500), `multiseed`, `conservatism`, `ltt_overhead`, `deferral`, `lowerbound`, `german`, `shift`, `shift_recover`, `grid_robustness` + their tables |
| Figure data | `scripts/make_tikz_data.py` | `manuscript/figures/*.dat`, `tk_scalars.tex` |
| Provenance + claims | `make_provenance.py`, `verify_claims.py` | `results/PROVENANCE.json`; `headline claims verified: 18/18` |

Runtime ~6–8 min on CPU. The base `run_experiments.py` stage alone does **not**
regenerate the R=500 validity check or the theorem and stress-test results;
`run_revision.py` is authoritative for those.

Datasets are fetched from OpenML on first run (Adult, Bank Marketing) and cached
under `data_cache/`. Each table is `\input` into the manuscript directly, so
regenerating refreshes the paper.

## Notes
- **Deterministic** given seeds; a bit-for-bit rerun yields the digests pinned in
  `PROVENANCE.md` / `results/PROVENANCE.json`.
- Build the PDF: `cd ../manuscript && latexmk -pdf main.tex`.
- `manuscript/main.tex` is the portable preprint build; `manuscript/main_sn.tex`
  is the Springer `sn-jnl` journal build (kept in lockstep), built the same way.
