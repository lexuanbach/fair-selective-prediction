#!/usr/bin/env python3
"""Run the fairness-constrained selective-prediction study end to end.

Produces, for a controlled synthetic dataset and the real Adult dataset:
  results/results_{synth,adult}.json
  results/table_{synth,adult}.tex
  manuscript/figures/{synth,adult}_group_error.pdf, *_coverage.pdf, *_alpha_sweep.pdf

Usage: python scripts/run_experiments.py [--alpha 0.1] [--delta 0.1]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = os.path.dirname(HERE)
PROJECT = os.path.dirname(ARTIFACT)
sys.path.insert(0, ARTIFACT)

from fsp import data, core, plots                       # noqa: E402
from fsp.stats import worst_group_error_ci, group_error_ci  # noqa: E402

FIG = os.environ.get("P5_FIG_DIR") or (os.path.join(PROJECT, "manuscript", "figures")
       if os.path.isdir(os.path.join(PROJECT, "manuscript")) else os.path.join(ARTIFACT, "figures"))
RES = os.path.join(ARTIFACT, "results")


def run_one(name, dat, alpha, delta):
    ev = core.evaluate(dat, alpha=alpha, delta=delta)
    groups = dat["groups"]
    m = ev["_masks"]

    # worst-group CI for each rule (bootstrap over test examples)
    wg_global = worst_group_error_ci((m["global"], m["corr"], m["grp"]), groups)
    wg_gconf = worst_group_error_ci((m["global_conformal"], m["corr"], m["grp"]),
                                    groups)
    wg_group = worst_group_error_ci((m["group"], m["corr"], m["grp"]), groups)

    # alpha sweep for the figure
    alphas = np.round(np.linspace(0.02, 0.20, 10), 3)
    sweep_g, sweep_c = [], []
    for a in alphas:
        e = core.evaluate(dat, alpha=float(a), delta=delta)
        sweep_g.append(e["global"]["worst_group_error"])
        sweep_c.append(e["group_conditional"]["worst_group_error"])

    # figures
    plots.plot_group_error_bars(groups, ev["global"]["group_error"],
                                ev["group_conditional"]["group_error"], alpha,
                                os.path.join(FIG, f"{name}_group_error.pdf"),
                                title=f"{name}: accepted error by group")
    plots.plot_group_coverage(groups, ev["global"]["group_coverage"],
                              ev["group_conditional"]["group_coverage"],
                              os.path.join(FIG, f"{name}_coverage.pdf"),
                              title=f"{name}: coverage by group")
    plots.plot_alpha_sweep(alphas, sweep_g, sweep_c,
                           os.path.join(FIG, f"{name}_alpha_sweep.pdf"))

    keys = ["coverage", "selective_error", "worst_group_error", "group_error",
            "group_coverage", "coverage_gap"]
    summary = {
        "dataset": name, "groups": groups, "base_acc": dat["base_acc"],
        "alpha": alpha, "delta": delta,
        "lambda_global": ev["lambda_global"],
        "lambda_global_conformal": ev["lambda_global_conformal"],
        "lambda_group": ev["lambda_group"],
        "global": {k: ev["global"][k] for k in keys},
        "global_conformal": {k: ev["global_conformal"][k] for k in keys},
        "group_conditional": {k: ev["group_conditional"][k] for k in keys},
        "worst_group_ci": {"global": wg_global, "global_conformal": wg_gconf,
                           "group_conditional": wg_group},
        "alpha_sweep": {"alpha": alphas.tolist(), "global": sweep_g,
                        "group_conditional": sweep_c},
    }
    summary["group_sizes"] = dat.get("group_sizes", {})
    with open(os.path.join(RES, f"results_{name}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    _write_table(summary, os.path.join(RES, f"table_{name}.tex"))
    _write_group_table(name, dat, ev, summary, os.path.join(RES,
                                                            f"table_{name}_groups.tex"))
    return summary


def _write_table(s, path):
    wg = s["worst_group_ci"]
    a = s["alpha"]
    def ci(t):
        return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    def row(label, key, wgkey):
        d = s[key]
        return (f"{label} & {d['coverage']:.3f} & {d['selective_error']:.3f} & "
                f"{ci(wg[wgkey])} & {d['coverage_gap']:.3f} \\\\")
    lines = [
        r"\begin{tabular}{lcccc}", r"\toprule",
        r"rule & coverage & marginal risk & worst-group risk [95\% CI] & cov.\ gap \\",
        r"\midrule",
        row(r"global, Chow (point)", "global", "global"),
        row(r"global, conformal", "global_conformal", "global_conformal"),
        row(r"group-cond.\ (ours)", "group_conditional", "group_conditional"),
        r"\midrule",
        f"\\multicolumn{{5}}{{l}}{{\\itshape target $\\alpha={a}$; "
        f"\\textbf{{violation}} if worst-group risk $>\\alpha$.}} \\\\",
        r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _write_group_table(name, dat, ev, summary, path):
    """Per-group size, accepted risk [95% CI], coverage, and deferral rate, for
    the global (Chow) baseline vs. the group-conditional rule (ours)."""
    m = ev["_masks"]
    groups = dat["groups"]
    sizes = dat.get("group_sizes", {g: 0 for g in groups})
    lines = [r"\begin{tabular}{lrcccc}", r"\toprule",
             r"group & $n$ & Chow risk [CI] & ours risk [CI] & Chow cov. "
             r"& ours cov. (defer) \\", r"\midrule"]
    for g in groups:
        cg = group_error_ci(m["global"], m["corr"], m["grp"], g)
        og = group_error_ci(m["group"], m["corr"], m["grp"], g)
        ccov = ev["global"]["group_coverage"][g]
        ocov = ev["group_conditional"]["group_coverage"][g]
        def ci(t):
            return "defer" if t[0] != t[0] else f"{t[0]:.3f} [{t[1]:.2f},{t[2]:.2f}]"
        gl = g.replace("_", "\\_").replace("&", "\\&").replace("+", "+")
        lines.append(f"{gl} & {sizes.get(g,0)} & {ci(cg)} & {ci(og)} & "
                     f"{ccov:.3f} & {ocov:.3f} ({1-ocov:.2f}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def sensitivity_study(dataset, group_attr, alpha, delta):
    """Grid-size, calibration-size, and delta-allocation sensitivity on a real
    dataset. Reports worst-group risk + coverage for the group-conditional rule."""
    base = data.load_real_scores(dataset, group_attr, seed=0)
    cc, cy, cg = base["cal"]; tc, ty, tg = base["test"]; groups = base["groups"]
    rng = np.random.default_rng(0)
    rows = {"grid": [], "cal_frac": []}
    for ng in [10, 25, 50, 100]:
        lam = core.calibrate_group(cc, cy, cg, groups, alpha, delta,
                                   method="conformal", n_grid=ng)
        acc = core.accept_group(tc, tg, lam)
        mt = core.selective_metrics(tc, ty, tg, acc, groups)
        rows["grid"].append({"n_grid": ng, "worst": mt["worst_group_error"],
                             "coverage": mt["coverage"]})
    n = len(cc)
    for frac in [0.25, 0.5, 1.0]:
        k = max(int(n * frac), 50)
        idx = rng.choice(n, size=k, replace=False)
        lam = core.calibrate_group(cc[idx], cy[idx], cg[idx], groups, alpha,
                                   delta, method="conformal")
        acc = core.accept_group(tc, tg, lam)
        mt = core.selective_metrics(tc, ty, tg, acc, groups)
        rows["cal_frac"].append({"cal_frac": frac, "n_cal": k,
                                "worst": mt["worst_group_error"],
                                "coverage": mt["coverage"]})
    with open(os.path.join(RES, "sensitivity.json"), "w") as f:
        json.dump(rows, f, indent=2)
    _write_sensitivity_table(rows, os.path.join(RES, "table_sensitivity.tex"))
    print(f"\n=== sensitivity ({dataset}/{group_attr}) ===")
    print(" grid:    ", [(r["n_grid"], round(r["worst"],3), round(r["coverage"],3))
                         for r in rows["grid"]])
    print(" cal_frac:", [(r["cal_frac"], round(r["worst"],3), round(r["coverage"],3))
                         for r in rows["cal_frac"]])
    return rows


def _write_validity_table(out, path):
    vr = out["violation_rate"]
    lines = [r"\begin{tabular}{lc}", r"\toprule",
             r"rule & true worst-group risk $>\alpha$ (frac. of draws) \\",
             r"\midrule",
             f"global, Chow (point) & {vr['global']:.2f} \\\\",
             f"global, conformal (marginal) & {vr['global_conformal']:.2f} \\\\",
             f"group-cond.\\ (ours) & \\textbf{{{vr['group_conditional']:.2f}}} \\\\",
             r"\midrule",
             f"\\multicolumn{{2}}{{l}}{{\\itshape target $\\le\\delta="
             f"{out['delta']}$; {out['R']} draws.}} \\\\",
             r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _write_sensitivity_table(rows, path):
    lines = [r"\begin{tabular}{llcc}", r"\toprule",
             r"axis & setting & worst-group risk & coverage \\", r"\midrule"]
    for r in rows["grid"]:
        lines.append(f"grid size & {r['n_grid']} & {r['worst']:.3f} & "
                     f"{r['coverage']:.3f} \\\\")
    lines.append(r"\midrule")
    for r in rows["cal_frac"]:
        lines.append(f"cal.\\ fraction & {r['cal_frac']:.2f} ($n{{=}}{r['n_cal']}$) "
                     f"& {r['worst']:.3f} & {r['coverage']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def validity_check(alpha, delta, R=100, seed0=0):
    """Numerical check of Proposition 1: over R independent draws, the fraction
    of times each rule's TRUE worst-group selective error exceeds alpha. The
    group-conditional rule must violate <= delta; group-blind rules need not.
    True error is estimated on a large fresh test set."""
    viol = {"global": 0, "global_conformal": 0, "group_conditional": 0}
    for s in range(R):
        cal = data.make_synthetic(seed=seed0 + s)
        big = data.make_synthetic(seed=10_000 + s)  # fresh, same config
        cc, cy, cg = cal["cal"]; groups = cal["groups"]
        tc, ty, tg = big["test"]
        lc = core.calibrate_global(cc, cy, alpha, delta, method="point")
        lg = core.calibrate_global(cc, cy, alpha, delta, method="conformal")
        lgr = core.calibrate_group(cc, cy, cg, groups, alpha, delta,
                                   method="conformal")
        for name, acc in [("global", core.accept_global(tc, lc)),
                          ("global_conformal", core.accept_global(tc, lg)),
                          ("group_conditional", core.accept_group(tc, tg, lgr))]:
            w = core.selective_metrics(tc, ty, tg, acc, groups)["worst_group_error"]
            if w == w and w > alpha + 1e-9:
                viol[name] += 1
    out = {"R": R, "alpha": alpha, "delta": delta,
           "violation_rate": {k: v / R for k, v in viol.items()}}
    # Write to a *smoke* file: the authoritative R=500 validity.json / table_validity.tex
    # are produced by run_revision.py (sequenced last in run_full.sh). Writing the
    # low-R smoke result here used to clobber the headline number -- avoid that.
    with open(os.path.join(RES, "validity_smoke.json"), "w") as f:
        json.dump(out, f, indent=2)
    _write_validity_table(out, os.path.join(RES, "table_validity_smoke.tex"))
    print("\n=== Proposition 1 validity (frac. of draws with true worst-group "
          f"error > alpha; ours must be <= delta={delta}) ===")
    for k, v in out["violation_rate"].items():
        print(f"  {k:>18}: {v:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--group-attr", default="sex")
    ap.add_argument("--validity-R", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)

    print("=== synthetic (controlled) ===")
    s1 = run_one("synth", data.make_synthetic(seed=0), args.alpha, args.delta)
    _print(s1)

    # Real datasets, multiple sensitive attributes + an intersectional setting.
    configs = [("adult", "sex"), ("adult", "race"), ("adult", "sex_race"),
               ("bank", "age")]
    for ds, ga in configs:
        name = f"{ds}_{ga}".replace("-", "")
        print(f"\n=== {ds} (real, group = {ga}) ===")
        dat = data.load_real_scores(ds, ga, seed=0)
        print(f" group sizes: {dat['group_sizes']}")
        s = run_one(name, dat, args.alpha, args.delta)
        _print(s)

    sensitivity_study("adult", "sex_race", args.alpha, args.delta)
    validity_check(args.alpha, args.delta, R=args.validity_R)


def _print(s):
    print(f" base acc {s['base_acc']:.3f} | alpha {s['alpha']}")
    print(f" {'rule':>20} {'cov':>6} {'marg.risk':>9} {'worst.grp':>9} {'covgap':>7}")
    for label, key in [("global Chow(point)", "global"),
                       ("global conformal", "global_conformal"),
                       ("group-cond (ours)", "group_conditional")]:
        d = s[key]
        print(f" {label:>20} {d['coverage']:6.3f} {d['selective_error']:9.3f} "
              f"{d['worst_group_error']:9.3f} {d['coverage_gap']:7.3f}")
    print(f" per-group error (Chow):  {({k: round(v,3) for k,v in s['global']['group_error'].items()})}")
    print(f" per-group error (ours):  {({k: round(v,3) for k,v in s['group_conditional']['group_error'].items()})}")


if __name__ == "__main__":
    main()
