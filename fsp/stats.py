"""Bootstrap confidence intervals (resample over the unit of analysis: examples)."""
from __future__ import annotations

import numpy as np


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    v = np.asarray(values, float)
    if len(v) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(lo), float(hi)


def worst_group_error_ci(masks, groups, n_boot=2000, seed=0):
    """Bootstrap CI for the worst-group selective error of an accept mask,
    resampling test examples. `masks` = (accept, corr, grp)."""
    accept, corr, grp = masks
    accept = np.asarray(accept, bool); corr = np.asarray(corr, int)
    grp = np.asarray(grp)
    rng = np.random.default_rng(seed)
    n = len(accept)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        a, c, g = accept[idx], corr[idx], grp[idx]
        errs = []
        for gg in groups:
            sel = (g == gg) & a
            if sel.any():
                errs.append((1 - c[sel]).mean())
        if errs:
            vals.append(max(errs))
    pt = _worst(accept, corr, grp, groups)
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)
    return float(pt), float(lo), float(hi)


def group_error_ci(accept, corr, grp, group, n_boot=2000, seed=0):
    """Bootstrap CI for ONE group's accepted (selective) error, resampling test
    examples. Returns (point, lo, hi); NaN if the group is fully deferred."""
    accept = np.asarray(accept, bool); corr = np.asarray(corr, int)
    grp = np.asarray(grp)
    rng = np.random.default_rng(seed)
    n = len(accept)
    sel0 = (grp == group) & accept
    pt = float((1 - corr[sel0]).mean()) if sel0.any() else float("nan")
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sel = (grp[idx] == group) & accept[idx]
        if sel.any():
            vals.append((1 - corr[idx][sel]).mean())
    if not vals:
        return pt, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return pt, float(lo), float(hi)


def _worst(accept, corr, grp, groups):
    errs = []
    for gg in groups:
        sel = (grp == gg) & accept
        if sel.any():
            errs.append((1 - corr[sel]).mean())
    return max(errs) if errs else float("nan")
