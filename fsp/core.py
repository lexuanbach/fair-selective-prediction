"""Conformal selective prediction: global vs group-conditional thresholds.

A prediction is ACCEPTED iff its confidence >= threshold, else ABSTAIN. We
calibrate the threshold so the accepted-prediction error is provably <= alpha:

  * GLOBAL (Chow / group-blind): one threshold lambda controlling the MARGINAL
    accepted error <= alpha. This is the standard selective-prediction rule.
  * GROUP-CONDITIONAL (ours): a per-group threshold lambda_g controlling EACH
    group's accepted error <= alpha simultaneously. The per-test level is split
    delta/(G * |Lambda|) -- delta/G across the G groups AND across the |Lambda|
    grid thresholds scanned per group -- so the union bound over all (group,
    threshold) pairs gives a simultaneous 1-delta guarantee with no uncorrected
    selection. (calibrate_group passes delta/G to calibrate_global, which divides
    by the grid size, composing to delta/(G|Lambda|).)

Both use a Clopper-Pearson (exact binomial) upper confidence bound, so the
guarantee is finite-sample and distribution-free under exchangeability.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta as _beta


def cp_upper(k: int, n: int, delta: float) -> float:
    """Clopper-Pearson 1-delta upper bound on a Binomial(n) error rate with k errors."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(_beta.ppf(1.0 - delta, k + 1, n - k))


def _grid(conf):
    return np.unique(np.concatenate([[0.0], np.sort(np.asarray(conf)), [1.0 + 1e-9]]))


def calibrate_global(conf, corr, alpha=0.1, delta=0.1, method="conformal",
                     n_grid=50, grid_correct=True):
    """Smallest threshold (max coverage) controlling the overall accepted error.

    method='point'    : smallest threshold whose POINT estimate of accepted
                        error <= alpha (Chow's rule -- standard selective
                        prediction, NO finite-sample guarantee).
    method='conformal': over a FIXED, data-independent grid of candidate
                        thresholds, test each with a Clopper-Pearson upper bound
                        at level delta/|grid| (Bonferroni). By a union bound the
                        bounds hold simultaneously w.p. 1-delta, so the
                        max-coverage selected (data-dependent) threshold satisfies
                        P(true accepted error <= alpha) >= 1-delta. This avoids
                        both grid-scan multiplicity and the small-n pathology.
    """
    conf = np.asarray(conf, float); corr = np.asarray(corr, int)
    if method == "point":
        for lam in _grid(conf):                # ascending: first feasible = max coverage
            acc = conf >= lam
            n = int(acc.sum())
            if n == 0:
                continue
            if (1 - corr[acc]).mean() <= alpha:
                return float(lam)
        return float(1.0 + 1e-9)
    # conformal: fixed coarse grid + Bonferroni union bound.
    # grid_correct=False drops the /|grid| penalty (NOT strictly valid; used only
    # to quantify how much coverage the union bound leaves on the table).
    grid = np.linspace(0.5, 0.99, n_grid)
    de = (delta / len(grid)) if grid_correct else delta
    for lam in grid:                            # ascending -> maximum coverage
        acc = conf >= lam
        n = int(acc.sum())
        if n == 0:
            continue
        if cp_upper(int((1 - corr[acc]).sum()), n, de) <= alpha:
            return float(lam)
    return float(1.0 + 1e-9)                     # cannot certify: abstain


def calibrate_global_fixedseq(conf, corr, alpha=0.1, delta=0.1, n_grid=50):
    """Fixed-sequence (Learn-then-Test) calibration: a VALID, less-conservative
    alternative to the Bonferroni-over-grid bound in calibrate_global.

    We scan the SAME fixed grid from the safest (highest) threshold downward and
    test each candidate's accepted error <= alpha with a Clopper-Pearson upper
    bound at the FULL level delta -- NO |grid| correction. Fixed-sequence testing
    controls the family-wise error at delta by the sequential structure (stop at
    the first non-rejection), so it spends no alpha on a Bonferroni split across
    the grid and therefore certifies a lower threshold (more coverage) than
    calibrate_global at matched validity. Returns the lowest certified threshold."""
    conf = np.asarray(conf, float); corr = np.asarray(corr, int)
    grid = np.linspace(0.5, 0.99, n_grid)
    best = float(1.0 + 1e-9)
    for lam in grid[::-1]:                       # highest (safest) first
        acc = conf >= lam
        n = int(acc.sum())
        if n == 0:
            continue                             # nothing accepted yet; proceed down
        if cp_upper(int((1 - corr[acc]).sum()), n, delta) <= alpha:
            best = float(lam)                    # certified; continue to lower (more coverage)
        else:
            break                                # fixed-sequence stops at first non-rejection
    return best


def calibrate_group(conf, corr, grp, groups, alpha=0.1, delta=0.1,
                    method="conformal", n_grid=50, grid_correct=True):
    """Per-group thresholds controlling each group's accepted error <= alpha,
    simultaneously at level 1-delta via a Bonferroni split (delta/G)."""
    conf = np.asarray(conf, float); corr = np.asarray(corr, int)
    grp = np.asarray(grp)
    G = len(groups)
    lam = {}
    for g in groups:
        m = grp == g
        lam[g] = calibrate_global(conf[m], corr[m], alpha=alpha,
                                  delta=delta / G, method=method, n_grid=n_grid,
                                  grid_correct=grid_correct)
    return lam


def calibrate_group_fixedseq(conf, corr, grp, groups, alpha=0.1, delta=0.1, n_grid=50):
    """Per-group fixed-sequence (Learn-then-Test) thresholds: each group's error
    <= alpha simultaneously at level 1-delta via the group Bonferroni split
    (delta/G) plus, WITHIN each group, fixed-sequence testing over the grid (no
    grid correction). Less conservative than calibrate_group at matched validity."""
    conf = np.asarray(conf, float); corr = np.asarray(corr, int)
    grp = np.asarray(grp)
    G = len(groups)
    lam = {}
    for g in groups:
        m = grp == g
        lam[g] = calibrate_global_fixedseq(conf[m], corr[m], alpha=alpha,
                                           delta=delta / G, n_grid=n_grid)
    return lam


def estimate_confidence_weights(cal_conf, test_conf, bins=20, clip=(0.1, 10.0)):
    """Importance weights w(c)=p_test(c)/p_cal(c) for covariate shift in the (label-free) confidence,
    estimated from a histogram ratio of UNLABELED calibration vs test confidences. Returns one weight per
    calibration point. Both inputs are available at deployment without any test labels."""
    cal_conf = np.asarray(cal_conf, float); test_conf = np.asarray(test_conf, float)
    edges = np.linspace(0.5, 1.0 + 1e-9, bins + 1)
    hc, _ = np.histogram(cal_conf, bins=edges, density=True)
    ht, _ = np.histogram(test_conf, bins=edges, density=True)
    ratio = np.divide(ht, hc, out=np.ones_like(ht), where=hc > 0)
    idx = np.clip(np.digitize(cal_conf, edges) - 1, 0, bins - 1)
    return np.clip(ratio[idx], clip[0], clip[1])


def calibrate_global_weighted(conf, corr, w, alpha=0.1, delta=0.1, n_grid=50):
    """Covariate-shift-robust calibration. We reweight the calibration accepted-errors by importance
    weights w (the estimated test/cal confidence density ratio) and certify each fixed grid threshold with
    a WEIGHTED upper confidence bound: the self-normalised weighted error plus a weighted-Hoeffding term
    using the effective sample size n_eff=(sum w)^2/sum w^2, at level delta/|grid|. Returns the smallest
    (max-coverage) threshold whose weighted upper bound on the shifted accepted error is <= alpha."""
    conf = np.asarray(conf, float); corr = np.asarray(corr, int); w = np.asarray(w, float)
    grid = np.linspace(0.5, 0.99, n_grid)
    de = delta / len(grid)
    for lam in grid:
        acc = conf >= lam
        if acc.sum() == 0:
            continue
        wa = w[acc]; err = (1 - corr[acc]).astype(float); sw = wa.sum()
        if sw <= 0:
            continue
        mean_w = float((wa * err).sum() / sw)
        n_eff = float(sw ** 2 / (wa ** 2).sum())
        ub = mean_w + np.sqrt(np.log(1.0 / de) / (2.0 * max(n_eff, 1.0)))
        if ub <= alpha:
            return float(lam)
    return float(1.0 + 1e-9)


def calibrate_group_weighted(cal_conf, cal_corr, cal_grp, test_conf, test_grp, groups,
                             alpha=0.1, delta=0.1, n_grid=50, bins=20):
    """Per-group covariate-shift-robust thresholds. For each group we estimate confidence importance
    weights from its UNLABELED calibration vs test confidences and certify with the weighted bound at
    level delta/G. Restores per-group control under covariate shift where the unweighted rule violates."""
    cal_conf = np.asarray(cal_conf, float); cal_corr = np.asarray(cal_corr, int)
    cal_grp = np.asarray(cal_grp); test_conf = np.asarray(test_conf, float); test_grp = np.asarray(test_grp)
    G = len(groups); lam = {}
    for g in groups:
        mc = cal_grp == g; mt = test_grp == g
        w = estimate_confidence_weights(cal_conf[mc], test_conf[mt], bins=bins)
        lam[g] = calibrate_global_weighted(cal_conf[mc], cal_corr[mc], w, alpha=alpha,
                                           delta=delta / G, n_grid=n_grid)
    return lam


def accept_global(conf, lam):
    return np.asarray(conf, float) >= lam


def accept_group(conf, grp, lam_dict):
    conf = np.asarray(conf, float); grp = np.asarray(grp)
    acc = np.zeros(len(conf), bool)
    for g, lam in lam_dict.items():
        acc |= (grp == g) & (conf >= lam)
    return acc


def selective_metrics(conf, corr, grp, accept, groups):
    """Coverage and selective error overall and per group; worst-group error."""
    corr = np.asarray(corr, int); grp = np.asarray(grp)
    accept = np.asarray(accept, bool)
    out = {"coverage": float(accept.mean())}
    acc_idx = accept
    out["selective_error"] = (float((1 - corr[acc_idx]).mean())
                              if acc_idx.any() else float("nan"))
    per_cov, per_err = {}, {}
    for g in groups:
        m = grp == g
        a = m & accept
        per_cov[g] = float(a.sum() / max(m.sum(), 1))
        per_err[g] = float((1 - corr[a]).mean()) if a.any() else float("nan")
    out["group_coverage"] = per_cov
    out["group_error"] = per_err
    finite = [v for v in per_err.values() if v == v]
    out["worst_group_error"] = max(finite) if finite else float("nan")
    out["coverage_gap"] = (max(per_cov.values()) - min(per_cov.values())
                           if per_cov else 0.0)
    return out


def evaluate(data, alpha=0.1, delta=0.1):
    """Run three policies on a packed dataset and return metrics + accept masks:
      * global (Chow): point-control of the MARGINAL accepted error (baseline).
      * global-conformal: CP-bound control of the MARGINAL error (ablation --
        a finite-sample MARGINAL guarantee, still group-blind).
      * group-conditional (ours): per-group CP control of EACH group's error.
    """
    cc, cy, cg = data["cal"]
    tc, ty, tg = data["test"]
    groups = data["groups"]

    lam_chow = calibrate_global(cc, cy, alpha, delta, method="point")
    lam_gconf = calibrate_global(cc, cy, alpha, delta, method="conformal")
    lam_grp = calibrate_group(cc, cy, cg, groups, alpha, delta, method="conformal")

    a_chow = accept_global(tc, lam_chow)
    a_gconf = accept_global(tc, lam_gconf)
    a_grp = accept_group(tc, tg, lam_grp)
    return {
        "alpha": alpha, "delta": delta,
        "lambda_global": lam_chow, "lambda_global_conformal": lam_gconf,
        "lambda_group": lam_grp,
        "global": selective_metrics(tc, ty, tg, a_chow, groups),
        "global_conformal": selective_metrics(tc, ty, tg, a_gconf, groups),
        "group_conditional": selective_metrics(tc, ty, tg, a_grp, groups),
        "_masks": {"global": a_chow, "global_conformal": a_gconf,
                   "group": a_grp, "corr": np.asarray(ty, int),
                   "grp": np.asarray(tg)},
    }
