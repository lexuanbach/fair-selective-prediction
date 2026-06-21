#!/usr/bin/env python3
"""Plain-assert tests (no pytest). Run: python tests/run_tests.py"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = os.path.dirname(HERE)
sys.path.insert(0, ARTIFACT)

from fsp import core, data
from fsp.core import cp_upper, calibrate_global, calibrate_group, selective_metrics


def approx(a, b, t=1e-6):
    return abs(a - b) <= t


def test_cp_upper_bounds():
    # 0 errors in n -> upper bound ~ -ln(delta)/n, between 0 and 1
    u = cp_upper(0, 100, 0.1)
    assert 0 < u < 0.1, u
    assert cp_upper(50, 100, 0.1) > 0.5
    assert cp_upper(5, 5, 0.1) == 1.0  # all errors -> no control


def test_global_controls_marginal_risk():
    rng = np.random.default_rng(0)
    n = 5000
    conf = 0.5 + 0.5 * rng.random(n)
    corr = (rng.random(n) < conf).astype(int)  # calibrated
    lam = calibrate_global(conf, corr, alpha=0.1, delta=0.1)
    acc = conf >= lam
    # realized accepted error should be <= alpha (w.h.p.) when feasible
    if acc.any():
        assert (1 - corr[acc]).mean() <= 0.13, (1 - corr[acc]).mean()


def test_group_conditional_controls_each_group():
    syn = data.make_synthetic(group_n=(6000, 2000), group_bias=(0.0, 0.05),
                              seed=1)
    ev = core.evaluate(syn, alpha=0.1, delta=0.1)
    # group-conditional: every group's accepted error <= alpha + slack
    for g, e in ev["group_conditional"]["group_error"].items():
        if e == e:
            assert e <= 0.14, (g, e)


def test_global_can_violate_worst_group():
    # the headline phenomenon: with unequal group quality, the GLOBAL rule's
    # worst-group accepted error exceeds the group-conditional rule's.
    syn = data.make_synthetic(group_n=(8000, 2000), group_bias=(0.0, 0.10),
                              seed=2)
    ev = core.evaluate(syn, alpha=0.1, delta=0.1)
    wg_global = ev["global"]["worst_group_error"]
    wg_group = ev["group_conditional"]["worst_group_error"]
    assert wg_global > wg_group + 0.02, (wg_global, wg_group)


def test_negative_control_equal_groups():
    # when groups are identical, group-conditional must not single out a group:
    # per-group thresholds ~equal => small coverage gap, and each group controlled.
    syn = data.make_synthetic(group_n=(8000, 8000), group_bias=(0.0, 0.0),
                              seed=3)
    ev = core.evaluate(syn, alpha=0.1, delta=0.1)
    assert ev["group_conditional"]["coverage_gap"] < 0.06, \
        ev["group_conditional"]["coverage_gap"]
    for g, e in ev["group_conditional"]["group_error"].items():
        if e == e:
            assert e <= 0.12, (g, e)


def test_fixedseq_valid_and_at_least_bonferroni_coverage():
    # fixed-sequence (Learn-then-Test) must control each group's accepted error <= alpha and recover
    # at least as much coverage as Bonferroni over the same grid.
    syn = data.make_synthetic(group_n=(8000, 4000), group_bias=(0.0, 0.05), seed=4)
    cc, cy, cg = syn["cal"]; tc, ty, tg = syn["test"]; groups = syn["groups"]
    lam_b = core.calibrate_group(cc, cy, cg, groups, 0.1, 0.1, method="conformal")
    lam_f = core.calibrate_group_fixedseq(cc, cy, cg, groups, 0.1, 0.1)
    mb = selective_metrics(tc, ty, tg, core.accept_group(tc, tg, lam_b), groups)
    mf = selective_metrics(tc, ty, tg, core.accept_group(tc, tg, lam_f), groups)
    assert mf["coverage"] >= mb["coverage"] - 1e-9, (mf["coverage"], mb["coverage"])
    for g, e in mf["group_error"].items():
        if e == e:
            assert e <= 0.14, (g, e)


def test_weighted_label_free_and_controls_under_covariate_shift():
    # weights are estimated from confidences ONLY (no labels), and the weighted rule controls the
    # worst group under a pure confidence covariate shift.
    d = data.make_covariate_shift(shift=1.0, seed=7)
    cc, cy, cg = d["cal"]; tc, ty, tg = d["test"]; groups = d["groups"]
    w = core.estimate_confidence_weights(np.asarray(cc), np.asarray(tc))
    assert len(w) == len(cc) and np.all(w > 0), "weights must be positive, one per cal point"
    lam = core.calibrate_group_weighted(cc, cy, cg, tc, tg, groups, 0.1, 0.1)
    m = selective_metrics(tc, ty, tg, core.accept_group(tc, tg, lam), groups)
    for g, e in m["group_error"].items():
        if e == e:
            assert e <= 0.14, (g, e)


def test_recalibration_restores_control_under_shift():
    # a labeled deployment sample (drawn from the shifted distribution) restores worst-group control;
    # stale (pre-shift) calibration leaves it violated.
    gn = (6000, 6000); shift = 0.10
    big = data.make_synthetic(group_n=gn, group_bias=(0.0, shift), seed=50001)
    tc, ty, tg = big["test"]; groups = big["groups"]
    stale = data.make_synthetic(group_n=gn, group_bias=(0.0, 0.0), seed=60001)["cal"]
    lam_stale = core.calibrate_group(*stale, groups=groups, alpha=0.1, delta=0.1, method="conformal")
    dep = data.make_synthetic(group_n=gn, group_bias=(0.0, shift), seed=40001)["cal"]
    lam_dep = core.calibrate_group(*dep, groups=groups, alpha=0.1, delta=0.1, method="conformal")
    w_stale = selective_metrics(tc, ty, tg, core.accept_group(tc, tg, lam_stale), groups)["worst_group_error"]
    w_dep = selective_metrics(tc, ty, tg, core.accept_group(tc, tg, lam_dep), groups)["worst_group_error"]
    assert w_stale > 0.1, w_stale                    # stale calibration violates under the shift
    assert w_dep <= 0.12, w_dep                      # deployment recalibration restores control


def test_metrics_shapes():
    conf = np.array([0.9, 0.8, 0.6, 0.95]); corr = np.array([1, 0, 1, 1])
    grp = np.array(["A", "A", "B", "B"])
    acc = conf >= 0.7
    m = selective_metrics(conf, corr, grp, acc, ["A", "B"])
    assert 0 <= m["coverage"] <= 1
    assert set(m["group_error"]) == {"A", "B"}


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t(); print("PASS", t.__name__)
        except AssertionError as e:
            failed += 1; print("FAIL", t.__name__, e)
        except Exception as e:  # noqa: BLE001
            failed += 1; print("ERROR", t.__name__, type(e).__name__, e)
    print(f"\n{len(tests)-failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
