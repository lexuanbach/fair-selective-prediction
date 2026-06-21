"""Figures for the paper (headless matplotlib)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "savefig.bbox": "tight"})


def plot_group_error_bars(groups, err_global, err_group, alpha, path, title=None):
    """Per-group accepted selective error under global vs group-conditional."""
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    x = np.arange(len(groups)); w = 0.38
    ax.bar(x - w / 2, [err_global[g] for g in groups], w, label="global (Chow)",
           color="#d95f02")
    ax.bar(x + w / 2, [err_group[g] for g in groups], w,
           label="group-conditional (ours)", color="#1b9e77")
    ax.axhline(alpha, ls="--", color="k", lw=1, label=f"target $\\alpha={alpha}$")
    ax.set_xticks(x); ax.set_xticklabels(groups, rotation=20, ha="right")
    ax.set_ylabel("selective error among accepted")
    if title:
        ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    fig.savefig(path); plt.close(fig)


def plot_alpha_sweep(alphas, worst_global, worst_group, path):
    """Worst-group selective error vs target alpha for the two rules."""
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot(alphas, worst_global, "o-", color="#d95f02", label="global (Chow)")
    ax.plot(alphas, worst_group, "s-", color="#1b9e77",
            label="group-conditional (ours)")
    ax.plot([min(alphas), max(alphas)], [min(alphas), max(alphas)], "k--", lw=1,
            label="target ($=\\alpha$)")
    ax.set_xlabel("target selective-risk level $\\alpha$")
    ax.set_ylabel("worst-group selective error (test)")
    ax.legend(fontsize=8)
    fig.savefig(path); plt.close(fig)


def plot_group_coverage(groups, cov_global, cov_group, path, title=None):
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    x = np.arange(len(groups)); w = 0.38
    ax.bar(x - w / 2, [cov_global[g] for g in groups], w, label="global (Chow)",
           color="#d95f02")
    ax.bar(x + w / 2, [cov_group[g] for g in groups], w,
           label="group-conditional (ours)", color="#1b9e77")
    ax.set_xticks(x); ax.set_xticklabels(groups, rotation=20, ha="right")
    ax.set_ylabel("coverage (accepted fraction)")
    if title:
        ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    fig.savefig(path); plt.close(fig)
