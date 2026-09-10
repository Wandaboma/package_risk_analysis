"""Plot adapted RTS against a two-dimensional criticality-maintenance score.

The two-dimensional score excludes replaceability and otherwise follows the
existing metric construction: geometric mean of full-cohort importance and
maintenance-risk ranks, followed by min-max normalization.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy.stats import kendalltau, pearsonr, spearmanr


HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parents[1]
COMBINED_CSV = EXPERIMENT_DIR / "result" / "crate_combined_criticality.csv"
RTS_CSV = EXPERIMENT_DIR / "result" / "misteriosse_rts" / "rts_scores.csv"
OUTPUT_DIR = HERE / "results"
OUTPUT_PNG = OUTPUT_DIR / "criticality_maintenance_vs_adapted_rts_spearman.png"
OUTPUT_PDF = OUTPUT_DIR / "criticality_maintenance_vs_adapted_rts_spearman.pdf"
OUTPUT_PAIRS = OUTPUT_DIR / "criticality_maintenance_vs_adapted_rts_matched.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "criticality_maintenance_correlation_summary.csv"


def minmax(values: np.ndarray) -> np.ndarray:
    low = float(np.nanmin(values))
    high = float(np.nanmax(values))
    if high <= low:
        return np.zeros_like(values, dtype=float)
    return (values - low) / (high - low)


def main() -> None:
    full = pd.read_csv(
        COMBINED_CSV,
        usecols=["crate_name", "rank_importance", "rank_risk"],
    ).rename(columns={"crate_name": "crate"})
    full["criticality_maintenance_raw"] = np.sqrt(
        full["rank_importance"].astype(float) * full["rank_risk"].astype(float)
    )
    full["criticality_maintenance_score"] = minmax(
        full["criticality_maintenance_raw"].to_numpy()
    )

    rts = pd.read_csv(RTS_CSV, usecols=["crate", "rts"])
    paired = full.merge(rts, on="crate", how="inner", validate="one_to_one").dropna()
    if len(paired) < 3:
        raise RuntimeError("At least three paired observations are required.")

    x_score = paired["criticality_maintenance_score"].to_numpy()
    y_score = paired["rts"].to_numpy()
    rho, p_value = spearmanr(x_score, y_score)
    pearson_r, pearson_p = pearsonr(x_score, y_score)
    kendall_tau, kendall_p = kendalltau(x_score, y_score)

    paired["criticality_maintenance_percentile"] = 100 * paired[
        "criticality_maintenance_score"
    ].rank(method="average", pct=True)
    paired["rts_percentile"] = 100 * paired["rts"].rank(method="average", pct=True)
    x = paired["criticality_maintenance_percentile"].to_numpy()
    y = paired["rts_percentile"].to_numpy()

    slope, intercept = np.polyfit(x, y, deg=1)
    line_x = np.array([0.0, 100.0])
    line_y = intercept + slope * line_x
    top_overlap = int(((x >= 90) & (y >= 90)).sum())
    top_each = int((x >= 90).sum())
    overlap_rate = 100 * top_overlap / top_each

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paired[
        [
            "crate",
            "rank_importance",
            "rank_risk",
            "criticality_maintenance_raw",
            "criticality_maintenance_score",
            "rts",
            "criticality_maintenance_percentile",
            "rts_percentile",
        ]
    ].sort_values("crate").to_csv(OUTPUT_PAIRS, index=False)
    pd.DataFrame(
        [
            {
                "comparison": "criticality + maintenance vs adapted RTS",
                "n": len(paired),
                "spearman_rho": rho,
                "spearman_p": p_value,
                "pearson_r": pearson_r,
                "pearson_p": pearson_p,
                "kendall_tau_b": kendall_tau,
                "kendall_p": kendall_p,
                "top_decile_overlap": top_overlap,
                "top_decile_size": top_each,
                "top_decile_overlap_percent": overlap_rate,
            }
        ]
    ).to_csv(OUTPUT_SUMMARY, index=False)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 13.5,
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
        xlabel="Criticality + maintenance percentile rank",
        ylabel="Adapted RTS percentile rank",
        title="Rank correspondence: criticality and maintenance versus adapted RTS",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#cbd5e1", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)

    p_text = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
    ax.text(
        0.025,
        0.975,
        f"Spearman ρ = {rho:.3f}\n{p_text}\nn = {len(paired):,}",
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
        "Two-dimensional score = geometric mean of full-cohort importance and maintenance-risk ranks; "
        "replaceability is excluded.",
        ha="center",
        va="bottom",
        fontsize=9.2,
        color="#475569",
    )
    fig.savefig(OUTPUT_PNG, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Spearman rho={rho:.6f}, p={p_value:.6g}, n={len(paired):,}")
    print(f"Pearson r={pearson_r:.6f}; Kendall tau-b={kendall_tau:.6f}")
    print(f"Top-decile overlap={top_overlap:,}/{top_each:,} ({overlap_rate:.2f}%)")
    print(f"Saved {OUTPUT_PNG}")
    print(f"Saved {OUTPUT_PDF}")
    print(f"Saved {OUTPUT_PAIRS}")


if __name__ == "__main__":
    main()
