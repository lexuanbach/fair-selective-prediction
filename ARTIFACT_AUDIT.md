# Artifact Audit — Fairness-Constrained Selective Prediction

Audit date: 2026-06-21. Reference hardware: any CPU (no GPU/API).

## 1. Executive Summary
The artifact establishes, with real measured numbers on three public datasets (Adult,
Bank Marketing, and German credit), that
a global selective-prediction threshold controls only marginal accepted error and
violates worst-group risk, while a group-conditional conformal threshold controls
every group simultaneously at a quantified coverage cost. **9/9 unit tests pass**;
**18/18 headline paper numbers** verify against committed JSONs (`verify_claims.py`);
the whole-folder gate `check_artifact.py` reports **`artifact check: pass`**.
Everything regenerates from one CPU command (`run_full.sh`, ~6–8 min).

## 2. Component completion
| Component | What it does | Tests | Status |
|---|---|---|---|
| `fsp/core.py` | CP UCB; global (point/conformal) & group-conditional thresholds; metrics | `test_cp_upper`,`test_*_controls*`,`test_global_can_violate*` | ✅ |
| `fsp/data.py` | controlled synthetic + Adult (sex/race/intersectional) + Bank + German loaders | exercised by `run_experiments` | ✅ |
| `fsp/stats.py` | bootstrap CIs; per-group & worst-group error CIs | exercised | ✅ |
| `scripts/run_experiments.py` | base datasets + per-group + sensitivity + validity tables/figures | — | ✅ |
| `scripts/run_revision.py` | validity@500, multiseed, conservatism, deferral boundary, lower bound, German credit, shift, shift recovery, grid robustness, LtT overhead | — | ✅ |

## 3. Test suite
**9/9** pass (`python tests/run_tests.py`), <5 s. Covers CP-bound correctness, that
group-conditional control holds per group, that the global rule **can** violate
worst-group risk (the phenomenon), and an equal-groups negative control.

## 4. Data provenance & result quality — measured vs projected
Every paper number is **🔬 measured** (no illustrative tables):
| Paper value | Source | Measured? |
|---|---|---|
| Adult/sex global 0.122 → ours 0.088 | `results_adult_sex.json` | ✅ |
| Adult/race 0.126 → 0.085; intersectional 0.139 → 0.087 | `results_adult_*` | ✅ |
| Bank/age 0.123 → 0.095 | `results_bank_age.json` | ✅ |
| German credit fail-safe: minority fully deferred (no threshold certifies) | `german.json` | ✅ |
| shift stress: violation 0.020 (no shift) → 0.640 (+0.10 drift); recovers with labeled sample | `shift.json`, `shift_recover.json` | ✅ |
| validity (R=500): ours 0.010 [0.003,0.023] ≤ δ; global 0.92; marginal-conf 0.20 | `validity.json` | ✅ |
| 5-seed robustness (holds on every config); conservatism (eff-α gap ~0.012) | `multiseed.json`, `conservatism.json` | ✅ |
| per-group risk[CI]/coverage/deferral; group sizes | `table_*_groups.tex` | ✅ |
Digests: `PROVENANCE.md` / `results/PROVENANCE.json`.

## 5. Reproducibility & build
Setup: `pip install -r requirements.txt`. Smoke (<1 min): `bash run_smoke.sh`.
Full: `bash run_full.sh`. Gates: `check_artifact.py`, `verify_claims.py` (18/18),
`make_provenance.py`. PDF: `cd ../manuscript && latexmk -pdf main.tex`.

## 6. Code quality
sklearn/numpy/scipy/matplotlib only. Model-agnostic interface: the method consumes
(confidence, correctness, group) triples, so any base classifier or LLM cascade
plugs in via `data.py`. Deterministic given `random_state=0`.

## 7. Known limitations & honest disclosure
- **Coverage cost is concentrated on the worst (over-confident) group** — which may
  be a majority (e.g. Male) or a minority (e.g. Asian-Pac-Islander) — up to full
  deferral (Other n=175; small intersectional cells). Reported per group, not hidden.
- **Exchangeability** assumed; distribution shift needs weighted/robust conformal.
- **Union bound is conservative**; LTT/e-values would recover coverage (future work).
- German credit (n=1000) is **included** as the fail-safe boundary (Result 6): its minority
  is too small to certify any per-group threshold at the target, so the rule fully defers
  rather than serving above target — the finite-sample boundary of Proposition 2 on real data.
- The adversarial multi-reviewer loop (skill Phase 8) has been run (round 1 →
  Major Revision; see `reviews/round1.md`); this revision addresses it.

## 8. ICDE-style artifact checklist
| Item | Status | Evidence |
|---|---|---|
| Runnable | ✅ | `run_smoke.sh`, 9/9 tests |
| Documented | ✅ | README + REPRODUCE + docstrings |
| Reproducible | ✅ | deterministic; digests in PROVENANCE |
| Complete | ✅ | all components implemented + tested |
| Data included | ✅ | OpenML fetched + cached; `results/` committed |
| No major bugs | ✅ | negative control + violation test; RCPS-sound calibration |
| Honest about limits | ✅ | coverage-harm + exchangeability disclosed (§7) |
| Independently verifiable | ✅ | `verify_claims.py` 18/18 + digested JSONs |

## 9. Detailed test analysis
- **Critical:** `test_global_can_violate_worst_group` (the phenomenon) and
  `test_group_conditional_controls_each_group` (the guarantee). **Negative
  control:** `test_negative_control_equal_groups` (identical groups ⇒ no group
  singled out). **Integration:** `verify_claims.py` re-derives headline numbers.

## 10. Performance characterization
Full run ~6–8 min on CPU (Adult HGB fit dominates; Bank is 45k rows). All
worst-group numbers carry bootstrap 95% CIs; per-group risks carry per-group CIs.
