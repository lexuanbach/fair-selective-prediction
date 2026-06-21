#!/usr/bin/env python3
"""Verify the paper's headline numbers against the committed result JSONs.
Prints one line per claim and a final N/N. Exit 0 iff all pass.
Run after scripts/run_experiments.py has populated results/.
"""
import json
import os
import sys

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
A = 0.1  # target alpha


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def approx(a, b, tol):
    return abs(a - b) <= tol


def claims():
    out = []
    # marginal-vs-group violation + control, per real config
    cfgs = [("adult_sex", "Adult/sex"), ("adult_race", "Adult/race"),
            ("adult_sex_race", "Adult/sex×race"), ("bank_age", "Bank/age")]
    for fn, label in cfgs:
        try:
            d = load(f"results_{fn}.json")
            gw = d["global"]["worst_group_error"]
            ow = d["group_conditional"]["worst_group_error"]
            out.append((f"{label}: global violates (>{A}), ours controls (<= {A}+slack)",
                        lambda gw=gw, ow=ow: (gw > A and ow <= A + 0.02,
                                              f"global {gw:.3f} / ours {ow:.3f}")))
        except Exception as e:  # noqa: BLE001
            out.append((f"results_{fn}.json", lambda e=e: (False, str(e))))
    # specific headline numbers
    try:
        s = load("results_adult_sex.json")
        out.append(("Adult/sex headline 0.122 -> 0.088",
                    lambda: (approx(s["global"]["worst_group_error"], 0.122, 0.01)
                             and approx(s["group_conditional"]["worst_group_error"], 0.088, 0.01),
                             f'{s["global"]["worst_group_error"]:.3f}/{s["group_conditional"]["worst_group_error"]:.3f}')))
    except Exception as e:  # noqa: BLE001
        out.append(("adult_sex headline", lambda e=e: (False, str(e))))
    # validity
    try:
        v = load("validity.json")["violation_rate"]
        out.append(("validity: ours <= delta; global & marginal-conf both > delta",
                    lambda: (v["group_conditional"] <= 0.10 and v["global"] >= 0.8
                             and v["global_conformal"] > 0.10,
                             f'ours {v["group_conditional"]:.3f} / global {v["global"]:.2f} / mconf {v["global_conformal"]:.2f}')))
    except Exception as e:  # noqa: BLE001
        out.append(("validity.json", lambda e=e: (False, str(e))))
    # sensitivity: control holds across grid sizes
    try:
        sn = load("sensitivity.json")
        worst = [r["worst"] for r in sn["grid"]]
        out.append(("sensitivity: worst-group control stable across grid sizes",
                    lambda: (max(worst) <= A + 0.02,
                             f'max worst over grid = {max(worst):.3f}')))
    except Exception as e:  # noqa: BLE001
        out.append(("sensitivity.json", lambda e=e: (False, str(e))))
    try:
        db = load("deferral.json")
        out.append(("Prop 2 (full-deferral characterization): deferred-iff-(min-grid-CP-upper>alpha) "
                    "matches observed full-deferral exactly across the size transition",
                    lambda: (db["exact_characterization_matches"] is True
                             and any(not r["observed_deferred"] for r in db["rows"])
                             and any(r["observed_deferred"] for r in db["rows"]),
                             f'exact match={db["exact_characterization_matches"]}, n* floor={db["n_star_floor"]:.1f}')))
    except Exception as e:  # noqa: BLE001
        out.append(("deferral.json", lambda e=e: (False, str(e))))
    try:
        lb = load("lowerbound.json")
        out.append(("converse: marginal Chow rule keeps marginal error ~alpha but worst-group stays "
                    ">alpha for ALL calibration sizes (marginal validity does not control the worst group)",
                    lambda: (lb["marginal_near_alpha"] is True
                             and lb["worst_group_exceeds_alpha_all_n"] is True,
                             f'min persistent gap = {lb["persistent_gap_min"]:+.3f}')))
        out.append(("Thm (converse, analytic): worst-group = marginal + b(G-1)/G under a common "
                    "confidence distribution; predicted gap matches measured across the bias sweep (n-indep.)",
                    lambda: (lb["analytic_gap"]["matches"] is True,
                             f'max|pred-obs| over bias sweep = {lb["analytic_gap"]["max_dev"]:.3f}')))
        out.append(("Thm scope boundary: under DIVERGENT per-group confidence distributions (common-"
                    "distribution hypothesis violated) the coverage-weighted gap departs from b(G-1)/G",
                    lambda: (lb["analytic_gap"]["out_of_scope"]["departs_from_in_scope"] is True,
                             f'out-of-scope gap {lb["analytic_gap"]["out_of_scope"]["observed_gap_mean"]:.3f} '
                             f'vs in-scope {lb["analytic_gap"]["out_of_scope"]["in_scope_predicted_gap"]:.3f}')))
    except Exception as e:  # noqa: BLE001
        out.append(("lowerbound.json", lambda e=e: (False, str(e))))
    try:
        ms = load("multiseed.json")
        out.append(("paired test: global worst-group risk exceeds ours on every config "
                    "(paired-t p<0.01, all positive mean diffs across seeds)",
                    lambda: (all(v["paired_mean_diff"] > 0 and v["paired_t_p"] < 0.01
                                 for v in ms.values()),
                             "; ".join(f'{k.split("_")[0]} d={v["paired_mean_diff"]:+.3f} p={v["paired_t_p"]:.3f}'
                                       for k, v in ms.items()))))
    except Exception as e:  # noqa: BLE001
        out.append(("multiseed.json paired test", lambda e=e: (False, str(e))))
    # coverage-efficiency: fixed-sequence (Learn-then-Test) recovers coverage AND stays valid
    try:
        cs = load("conservatism.json")
        out.append(("coverage-efficiency: fixed-sequence (LtT) recovers coverage over Bonferroni "
                    "while keeping worst-group risk <= alpha on every config",
                    lambda: (all(o["fixed_sequence"]["coverage"] >= o["bonferroni"]["coverage"]
                                 and o["fixed_sequence"]["worst_group_error"] <= A + 0.02
                                 for o in cs.values()),
                             "; ".join(f'{k.split("_")[1]}: {o["bonferroni"]["coverage"]:.3f}->'
                                       f'{o["fixed_sequence"]["coverage"]:.3f}' for k, o in cs.items()))))
    except Exception as e:  # noqa: BLE001
        out.append(("conservatism.json fixed-seq", lambda e=e: (False, str(e))))
    try:
        vfs = load("validity.json")["violation_rate"]["group_conditional_fixedseq"]
        out.append(("validity: fixed-sequence (LtT) group rule also controls (<= delta)",
                    lambda: (vfs <= 0.10, f"LtT violation {vfs:.3f}")))
    except Exception as e:  # noqa: BLE001
        out.append(("validity.json fixed-seq", lambda e=e: (False, str(e))))
    # distribution-shift / exchangeability stress test
    try:
        sh = load("shift.json")
        z = sh["rows"][0]["violation_rate"]; hi = sh["rows"][-1]["violation_rate"]
        out.append(("distribution shift: ours controls (<= delta) under exchangeability (shift 0) but "
                    "the violation rate rises steeply as the deployment shift grows",
                    lambda: (z <= 0.10 and hi > z + 0.1,
                             f'shift 0: {z:.3f} -> shift {sh["rows"][-1]["shift"]}: {hi:.3f}')))
    except Exception as e:  # noqa: BLE001
        out.append(("shift.json", lambda e=e: (False, str(e))))
    # third real dataset (German credit): fail-safe deferral vs global silent violation
    try:
        ge = load("german.json")
        out.append(("German credit (3rd real dataset): ours fully defers (fails safe) while the global "
                    "rule still violates worst-group risk on a majority of seeds",
                    lambda: (ge["ours_fully_defers"] is True
                             and ge["global_violates_n"] >= ge["n_seeds"] // 2,
                             f'global violates {ge["global_violates_n"]}/{ge["n_seeds"]}; ours cov '
                             f'{ge["ours_coverage_mean"]:.3f}')))
    except Exception as e:  # noqa: BLE001
        out.append(("german.json", lambda e=e: (False, str(e))))
    # shift recovery: a small labeled deployment sample restores control under the deployment shift
    try:
        sr = load("shift_recover.json")
        out.append(("shift recovery: stale calibration violates under the deployment shift, but "
                    "recalibrating on a small labeled deployment sample restores control (<= delta); "
                    "the approximate label-free weighted-conformal variant empirically controls "
                    "(<= delta) in this synthetic pure-confidence covariate-shift check (not an exact "
                    "finite-sample guarantee)",
                    lambda: (sr["stale_violation"] > 0.2 and sr["recovered"] is True
                             and sr["weighted_covshift_violation"] <= 0.10,
                             f'stale {sr["stale_violation"]:.3f} -> controlled at n_deploy>='
                             f'{sr["min_n_deploy_for_control"]}; wtd cov-shift '
                             f'{sr["weighted_covshift_violation"]:.3f}')))
    except Exception as e:  # noqa: BLE001
        out.append(("shift_recover.json", lambda e=e: (False, str(e))))
    # grid robustness: worst-group control holds across grid lower bounds and a data-driven grid
    try:
        gr = load("grid_robustness.json")
        out.append(("grid robustness: worst-group control holds across grid lower bounds and a "
                    "per-group quantile grid (the fixed [0.5,0.99] grid is not load-bearing)",
                    lambda: (gr["control_all"] is True,
                             "; ".join(f'{r["grid"]}: {r["worst"] if r["worst"]==r["worst"] else "defer"}'
                                       for r in gr["rows"]))))
    except Exception as e:  # noqa: BLE001
        out.append(("grid_robustness.json", lambda e=e: (False, str(e))))
    return out


def main():
    cs = claims()
    npass = 0
    for desc, pred in cs:
        try:
            ok, actual = pred()
        except Exception as e:  # noqa: BLE001
            ok, actual = False, f"ERROR {e}"
        npass += ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {desc}  ({actual})")
    print(f"\nheadline claims verified: {npass}/{len(cs)}")
    sys.exit(0 if npass == len(cs) else 1)


if __name__ == "__main__":
    main()
