#!/usr/bin/env python3
"""Generate publication-style diagnostic plot from Exp 1 `pr_atlas.json`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    atlas_path = Path(sys.argv[1])
    out_png = Path(sys.argv[2]) if len(sys.argv) > 2 else atlas_path.with_name("pr_atlas_plot.png")
    data = json.loads(atlas_path.read_text())
    s1 = data["agg_vs_base_s1"]
    tu = data["agg_vs_teacher_tau"]
    blks = np.array([r["block"] for r in s1])

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, facecolor="#fcfcfb")
    for ax in axes:
        ax.set_facecolor("#fcfcfb")
        ax.grid(True, color="#e1e0d9", linewidth=0.8)
        ax.axvspan(21, 41, color="#f5e6cc", alpha=0.35, label="MOSS DeBand / Rank-1 zone (B21-41)" if ax is axes[0] else None)

    axes[0].plot(blks, [r["pr_ratio"] for r in s1], "o-", color="#2a78d6", label="PR(Turbo S1) / PR(Base S1)")
    axes[0].plot(blks, [r["pr_ratio"] for r in tu], "s-", color="#d6452a", label=f"PR(Turbo S1) / PR(Teacher tau={data['teacher_tau']})")
    axes[0].axhline(1.0, color="#888", linestyle="--", linewidth=1)
    axes[0].set_ylabel("PR Ratio (lower = collapsed)")
    axes[0].set_title(f"MOSS-Image 42-Block Activation PR Cliff & Counterfactual Suppression (N={data['n_seeds']} x 4 prompts)")
    axes[0].legend(loc="lower left", fontsize=9)

    axes[1].plot(blks, [r["gamma_w16"] for r in s1], "o-", color="#2a78d6", label="Weighted top-16 gamma (vs Base S1)")
    axes[1].plot(blks, [r["gamma_pc1"] for r in s1], "^--", color="#689f38", label="PC1 gamma (vs Base S1)")
    axes[1].plot(blks, [r["gamma_w16"] for r in tu], "s-", color="#d6452a", label=f"Weighted top-16 gamma (vs Teacher tau={data['teacher_tau']})")
    axes[1].axhline(0.0, color="#888", linestyle="--", linewidth=1)
    axes[1].set_ylabel("Suppression score gamma_k")
    axes[1].legend(loc="upper left", fontsize=9)

    axes[2].plot(blks, [r["tv_ratio"] for r in s1], "o-", color="#2a78d6", label="Total Variance ratio (Turbo/Base S1)")
    axes[2].plot(blks, [r["conc_ratio"] for r in s1], "s-", color="#8e24aa", label="Concentration ratio (Turbo/Base S1)")
    axes[2].plot(blks, [r["mu_l2_rel"] for r in s1], "d--", color="#e65100", label="Relative mean shift ||mu|| / ||base||")
    axes[2].set_xlabel("MOSS-Image Transformer Block (0..41)")
    axes[2].set_ylabel("Ratio")
    axes[2].legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_png, dpi=140, facecolor="#fcfcfb")
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
