"""Datasets: real (Adult / OpenML) and a controlled synthetic generator.

Both return arrays of (confidence, correct, group) — the only quantities the
selective-prediction machinery needs — so the synthetic study and the real study
exercise the SAME code path.
"""
from __future__ import annotations

import os
import numpy as np


# --------------------------------------------------------------------------
# Real data (OpenML): Adult (sex/race/intersectional) and German credit.
# --------------------------------------------------------------------------
def _load_frame(dataset: str):
    from sklearn.datasets import fetch_openml
    cache = os.path.join(os.path.dirname(__file__), "..", "data_cache")
    os.makedirs(cache, exist_ok=True)
    if dataset == "adult":
        d = fetch_openml("adult", version=2, as_frame=True, data_home=cache)
        df = d.frame.copy()
        tcol = "class" if "class" in df.columns else df.columns[-1]
        y = df[tcol].astype(str).str.contains(">50K").astype(int).to_numpy()
        return df.drop(columns=[tcol]), y
    if dataset == "credit-g":
        d = fetch_openml("credit-g", version=1, as_frame=True, data_home=cache)
        df = d.frame.copy()
        tcol = "class" if "class" in df.columns else df.columns[-1]
        y = (df[tcol].astype(str) == "good").astype(int).to_numpy()
        return df.drop(columns=[tcol]), y
    if dataset == "bank":
        # Bank Marketing (OpenML 'bank-marketing'); V1 is age, target Class in {1,2}.
        d = fetch_openml("bank-marketing", version=1, as_frame=True, data_home=cache)
        df = d.frame.copy()
        y = (df["Class"].astype(str) == "2").astype(int).to_numpy()
        return df.drop(columns=["Class"]), y
    raise ValueError(f"unknown dataset {dataset}")


def _derive_groups(dataset: str, X, group_attr: str):
    if dataset == "adult" and group_attr == "sex":
        return X["sex"].astype(str).to_numpy()
    if dataset == "adult" and group_attr == "race":
        return X["race"].astype(str).to_numpy()
    if dataset == "adult" and group_attr in ("sex_race", "intersectional"):
        # intersectional groups; several are small (stresses calibration size)
        return (X["sex"].astype(str) + "+" + X["race"].astype(str)).to_numpy()
    if dataset == "credit-g" and group_attr == "age":
        return np.where(X["age"].astype(float) <= 25, "age<=25", "age>25")
    if dataset == "credit-g" and group_attr == "sex":
        ps = X["personal_status"].astype(str)
        return np.where(ps.str.contains("female"), "female", "male")
    if dataset == "bank" and group_attr == "age":
        a = X["V1"].astype(float)  # V1 = age
        return np.select([a <= 30, a <= 50], ["age<=30", "age31-50"], "age>50")
    raise ValueError(f"unknown ({dataset}, {group_attr})")


def load_real_scores(dataset: str = "adult", group_attr: str = "sex",
                     seed: int = 0, test_size: float = 0.4, cal_size: float = 0.3,
                     min_group: int = 30):
    """Train a gradient-boosted classifier and return held-out
    (confidence, correct, group) for a calibration split and a test split.

    confidence = max class prob; correct = 1 if argmax == label. Groups with
    fewer than `min_group` test points are merged into an 'other' bucket so
    per-group estimates are meaningful (sizes reported by the caller).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import train_test_split

    X, y = _load_frame(dataset)
    g = _derive_groups(dataset, X, group_attr).astype(object)
    for c in X.columns:
        if str(X[c].dtype) in ("object", "category"):
            X[c] = X[c].astype("category")

    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=test_size + cal_size,
                                random_state=seed, stratify=y)
    cal, te = train_test_split(rest, test_size=test_size / (test_size + cal_size),
                               random_state=seed, stratify=y[rest])
    clf = HistGradientBoostingClassifier(
        categorical_features="from_dtype", random_state=seed,
        max_iter=200, learning_rate=0.1)
    clf.fit(X.iloc[tr], y[tr])

    # merge tiny groups (by overall frequency) into 'other'
    uniq, cnt = np.unique(g, return_counts=True)
    keep = {u for u, c in zip(uniq, cnt) if c >= max(min_group * 3, 60)}
    g = np.array([gi if gi in keep else "other" for gi in g], dtype=object)

    def pack(ix):
        proba = clf.predict_proba(X.iloc[ix])
        return proba.max(axis=1), (proba.argmax(axis=1) == y[ix]).astype(int), g[ix]

    cc, cy, cg = pack(cal)
    tc, ty, tg = pack(te)
    groups = sorted(set(tg))
    sizes = {gg: int((tg == gg).sum()) for gg in groups}
    return {"cal": (cc, cy, cg), "test": (tc, ty, tg), "groups": groups,
            "group_sizes": sizes, "base_acc": float((cy.mean() + ty.mean()) / 2)}


def load_adult_scores(group_attr: str = "sex", seed: int = 0, **kw):
    """Backward-compatible wrapper."""
    return load_real_scores("adult", group_attr, seed, **kw)


# --------------------------------------------------------------------------
# Controlled synthetic generator: G groups with different score quality.
# --------------------------------------------------------------------------
def make_synthetic(group_n=(40000, 40000), group_bias=(0.0, 0.05), seed=0):
    """Generate (confidence, correct, group) for G groups that differ in
    CALIBRATION and SIZE -- the realistic fairness failure.

    Every group draws confidences from the same distribution, but group g's
    correctness probability at reported confidence c is c - bias_g: a positive
    bias means the model is OVER-CONFIDENT on that group. When the over-confident
    group is a MINORITY (small group_n), a global threshold -- set to control the
    MARGINAL error, which the majority dominates -- accepts the minority's
    predictions at an error far ABOVE the target alpha. A per-group threshold must
    accept only the minority's most confident cases (lower coverage) to hold its
    error down. bias=0 is well-calibrated.
    """
    rng = np.random.default_rng(seed)
    confs, corrs, groups = [], [], []
    for gi, (n_g, bias) in enumerate(zip(group_n, group_bias)):
        c = 0.5 + 0.5 * rng.beta(2.5, 2.0, size=n_g)  # same dist per group
        c = np.clip(c, 0.5, 0.999)
        p_correct = np.clip(c - bias, 0.0, 1.0)  # over-confidence shifts down
        y = (rng.random(n_g) < p_correct).astype(int)
        confs.append(c); corrs.append(y)
        groups.append(np.full(n_g, f"G{gi}"))
    conf = np.concatenate(confs); corr = np.concatenate(corrs)
    grp = np.concatenate(groups)
    perm = rng.permutation(len(conf))
    conf, corr, grp = conf[perm], corr[perm], grp[perm]
    half = len(conf) // 2
    tg = grp[half:]
    groups = [f"G{i}" for i in range(len(group_bias))]
    return {"cal": (conf[:half], corr[:half], grp[:half]),
            "test": (conf[half:], corr[half:], tg),
            "groups": groups,
            "group_sizes": {g: int((tg == g).sum()) for g in groups},
            "base_acc": float(corr.mean())}


def make_covariate_shift(n=8000, bias=0.05, shift=0.0, seed=0):
    """Two-group synthetic with a pure COVARIATE shift in the minority's (label-free) confidence between
    calibration and test, while the per-confidence error function p_correct(c)=c-bias_g is UNCHANGED, so
    P(correct | confidence) is identical at calibration and test -- the assumption weighted conformal
    targets. The minority's calibration confidence concentrates at high values (Beta(2.5,2)); at test it
    shifts mass toward lower confidence (Beta interpolated toward (2.0,3.5)) by `shift` in [0,1]. A fixed
    threshold calibrated on the calibration distribution then accepts a higher-error test sub-population,
    so the unweighted per-group rule violates, while reweighting by the confidence density ratio recovers
    control. G0 is the well-calibrated majority (no shift); G1 the over-confident minority that shifts."""
    rng = np.random.default_rng(seed)
    biases = {"G0": 0.0, "G1": bias}
    a0, b0 = 2.5, 2.0
    a1, b1 = (1 - shift) * 2.5 + shift * 2.0, (1 - shift) * 2.0 + shift * 3.5   # test-minority shift
    n0, n1 = 3 * n, n

    def draw(a, b, m, g):
        c = np.clip(0.5 + 0.5 * rng.beta(a, b, size=m), 0.5, 0.999)
        y = (rng.random(m) < np.clip(c - biases[g], 0.0, 1.0)).astype(int)
        return c, y, np.full(m, g)

    cc0, cy0, cg0 = draw(a0, b0, n0, "G0")          # calibration majority
    cc1, cy1, cg1 = draw(2.5, 2.0, n1, "G1")        # calibration minority (unshifted)
    tc0, ty0, tg0 = draw(a0, b0, n0, "G0")          # test majority (no shift)
    tc1, ty1, tg1 = draw(a1, b1, n1, "G1")          # test minority (shifted confidence)
    cal = (np.concatenate([cc0, cc1]), np.concatenate([cy0, cy1]), np.concatenate([cg0, cg1]))
    test = (np.concatenate([tc0, tc1]), np.concatenate([ty0, ty1]), np.concatenate([tg0, tg1]))
    return {"cal": cal, "test": test, "groups": ["G0", "G1"]}
