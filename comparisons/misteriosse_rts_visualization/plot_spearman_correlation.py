"""Publication-ready rank-rank visualization of our metric versus adapted RTS."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy.stats import spearmanr


HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parents[1]
INPUT_CSV = EXPERIMENT_DIR / "result" / "misteriosse_rts" / "our_vs_rts_matched.csv"
OUTPUT_DIR = HERE / "results"
OUTPUT_PNG = OUTPUT_DIR / "our_metric_vs_adapted_rts_spearman.png"
OUTPUT_PDF = OUTPUT_DIR / "our_metric_vs_adapted_rts_spearman.pdf"


def main() -> None:
    df = pd.read_csv(INPUT_CSV, usecols=["crate", "our_score", "rts"]).dropna()
    if len(df) < 3:
        raise RuntimeError("At least three paired observations are required.")

    rho, p_value = spearmanr(df["our_score"], df["rts"])
    df["our_percentile"] = 100 * df["our_score"].rank(method="average", pct=True)
    df["rts_percentile"] = 100 * df["rts"].rank(method="average", pct=True)

    x = df["our_percentile"].to_numpy()
    y = df["rts_percentile"].to_numpy()
    slope, intercept = np.polyfit(x, y, deg=1)
    line_x = np.array([0.0, 100.0])
    line_y = intercept + slope * line_x

    top_decile = (x >= 90) & (y >= 90)
    top_each = int((x >= 90).sum())
    top_overlap = int(top_decile.sum())
    overlap_rate = 100 * top_overlap / top_each

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 14,
            "axes.labelsize": 11.5,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
        }
    )

    fig, ax = plt.subplots(figsize=(8.3, 7.2), constrained_layout=True)
    ax.axvspan(90, 100, ymin=0.9, ymax=1.0, color="#f59e0b", alpha=0.14, zorder=0)
    density = ax.hexbin(
        x,
        y,
        gridsize=55,
        extent=(0, 100, 0, 100),
        mincnt=1,
        cmap="viridis",
        norm=LogNorm(),
        linewidths=0,
        zorder=1,
    )
    ax.plot(
        line_x,
        line_x,
        color="#64748b",
        linestyle=(0, (4, 4)),
        linewidth=1.4,
        label="Perfect rank agreement",
        zorder=2,
    )
    ax.plot(
        line_x,
        line_y,
        color="#dc2626",
        linewidth=2.0,
        label="Fitted rank trend",
        zorder=3,
    )
    ax.axvline(90, color="#f59e0b", linewidth=1.0, alpha=0.8)
    ax.axhline(90, color="#f59e0b", linewidth=1.0, alpha=0.8)

    ax.set(
        xlim=(0, 100),
        ylim=(0, 100),
        xlabel="Proposed metric percentile rank",
        ylabel="Adapted RTS percentile rank",
        title="Rank correspondence between the proposed metric and adapted RTS",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#cbd5e1", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)

    p_text = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
    ax.text(
        0.025,
        0.975,
        f"Spearman ρ = {rho:.3f}\n{p_text}\nn = {len(df):,}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#94a3b8", "alpha": 0.94},
        zorder=5,
    )
    ax.text(
        0.975,
        0.975,
        f"Top-decile overlap\n{top_overlap:,} packages ({overlap_rate:.1f}%)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#fffbeb", "edgecolor": "#f59e0b", "alpha": 0.96},
        zorder=5,
    )

    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    colorbar = fig.colorbar(density, ax=ax, pad=0.025, fraction=0.05)
    colorbar.set_label("Package count per hexagon (log scale)")

    fig.text(
        0.5,
        0.012,
        "Percentile ranks are used because adapted RTS is extremely right-skewed. "
        "The near-horizontal fitted trend indicates negligible rank agreement.",
        ha="center",
        va="bottom",
        fontsize=9.2,
        color="#475569",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Spearman rho={rho:.6f}, p={p_value:.6g}, n={len(df):,}")
    print(f"Top-decile overlap={top_overlap:,}/{top_each:,} ({overlap_rate:.2f}%)")
    print(f"Saved {OUTPUT_PNG}")
    print(f"Saved {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
