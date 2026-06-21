# PROVENANCE — expected-output digests and reproduction pins

Pins the **expected outputs** of every result file backing a table/figure. A
bit-for-bit rerun yields identical SHA-256 digests. `verify_claims.py` confirms
the headline numbers (**18/18**); `check_artifact.py` re-verifies every digest
against the canonical manifest `results/PROVENANCE.json` (**36** files).

## Pins
| Item | Value |
|---|---|
| Datasets | Adult (OpenML v2), Bank Marketing (OpenML), German credit (n=1000, fail-safe boundary, Result 6); fetched + cached in `data_cache/` |
| Group structures | Adult sex / race (5) / sex×race (10); Bank age bins; German sex |
| Base model | `HistGradientBoostingClassifier` (sklearn), `random_state=0` |
| Splits | train/cal/test via `train_test_split(random_state=0)`, stratified |
| α, δ | 0.1, 0.1; conformal grid = 50 fixed thresholds; Bonferroni δ/(G·|grid|) |
| Validity | 500 draws (authoritative `validity.json`; the read-only smoke uses 50, in `validity_smoke.json`) |
| Dependency spec | `requirements.txt` |
| Reference hardware | any CPU (no GPU/API) |
| Python | 3.10+ (tested on 3.14) |
| Claim audit | `python verify_claims.py` → 18/18; gate `python check_artifact.py` |

## Expected-output digests (`results/`)
The canonical manifest is `results/PROVENANCE.json`; `check_artifact.py` verifies
all 36 digests against it. Regenerate this table with
`python make_provenance.py results --md`. (SHA-256 truncated to 16 hex chars.)

| Result file | SHA-256 (first 16) | Bytes |
|---|---|---|
| `conservatism.json` | `d6cce8b069ab7a7b…` | 1065 |
| `deferral.json` | `68e4883d85272fd9…` | 1438 |
| `german.json` | `4d30a987bf888e18…` | 717 |
| `grid_robustness.json` | `e47017ca3f2c8954…` | 734 |
| `lowerbound.json` | `4c14c8c366bc9278…` | 2306 |
| `ltt_overhead.json` | `9e92127db80a3ab9…` | 158 |
| `multiseed.json` | `641def0c1abc0c6b…` | 3273 |
| `results_adult_race.json` | `ac5a76b192caf1b3…` | 3534 |
| `results_adult_sex.json` | `0e24b924969fc2a6…` | 2605 |
| `results_adult_sex_race.json` | `c4ed6d16fe05e099…` | 5529 |
| `results_bank_age.json` | `2627e1f3c5a21f0a…` | 2828 |
| `results_synth.json` | `7456c89859e84f31…` | 2434 |
| `sensitivity.json` | `f606cef9df51b1a8…` | 853 |
| `shift.json` | `59bcbcae819d4826…` | 1191 |
| `shift_recover.json` | `055109d0d2bea00f…` | 1061 |
| `table_adult_race.tex` | `f68f489a82cc0604…` | 464 |
| `table_adult_race_groups.tex` | `8a140e1f8fbddd06…` | 556 |
| `table_adult_sex.tex` | `2bd9c9217752a73e…` | 464 |
| `table_adult_sex_groups.tex` | `8186df77ac709c34…` | 308 |
| `table_adult_sex_race.tex` | `4d050370bfd119ba…` | 464 |
| `table_adult_sex_race_groups.tex` | `9f05a6650af93221…` | 982 |
| `table_bank_age.tex` | `49699a5dcb6de10c…` | 464 |
| `table_bank_age_groups.tex` | `6a9cd8f5594717ff…` | 393 |
| `table_conservatism.tex` | `3e58751fb7f39b62…` | 420 |
| `table_german.tex` | `626399ac6f27eacd…` | 393 |
| `table_grid_robustness.tex` | `90f3379b345a7877…` | 263 |
| `table_multiseed.tex` | `864eb3709c042d36…` | 399 |
| `table_sensitivity.tex` | `d8932ece32b006f8…` | 423 |
| `table_shift.tex` | `8933d584fd4532f9…` | 434 |
| `table_shift_recover.tex` | `c4ed4aea5848196d…` | 459 |
| `table_synth.tex` | `ea7906f48fd74e35…` | 464 |
| `table_synth_groups.tex` | `2118e78fa1884805…` | 291 |
| `table_validity.tex` | `e330fbce1a3331f1…` | 434 |
| `table_validity_smoke.tex` | `dffe97d68aabd6fc…` | 308 |
| `validity.json` | `703c3710f328d2c0…` | 571 |
| `validity_smoke.json` | `33b0499a345d7b56…` | 152 |

## Archived vs regenerated
- **Regenerated on demand** (cheap, CPU): all of the above via `bash run_full.sh`.
- **Not committed** (fetched on demand): `data_cache/` (Adult, Bank from OpenML).
