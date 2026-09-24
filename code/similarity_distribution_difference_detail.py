"""
Detailed paired differences for the recommendation similarity distributions.

This script reads the pair-level output from similarity_average_distribution.py
and computes how much each recommendation distribution differs from the
background candidate distributions for the same deprecated crate.

Outputs:
  - result/similarity_distribution_difference_pairs.csv
  - result/similarity_distribution_difference_summary.csv
  - graph/similarity_difference_distribution.png
  - graph/similarity_difference_distribution.eps
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "result"
GRAPH_DIR = ROOT / "graph"

INPUT_CSV = RESULT_DIR / "similarity_average_distribution_pairs.csv"
PAIR_OUT_CSV = RESULT_DIR / "similarity_distribution_difference_pairs.csv"
SUMMARY_OUT_CSV = RESULT_DIR / "similarity_distribution_difference_summary.csv"
OUT_PNG = GRAPH_DIR / "similarity_difference_distribution.png"
OUT_EPS = GRAPH_DIR / "similarity_difference_distribution.eps"

METHOD_COLUMNS = {
    "Ground truth": "groundtruth_similarity",
    "Top-100 avg.": "top100_average_similarity",
    "Top-50 avg.": "top50_average_similarity",
    "Top-20 avg.": "top20_average_similarity",
    "Top-10 avg.": "top10_average_similarity",
    "Top-5 avg.": "top5_average_similarity",
    "Top-3 avg.": "top3_average_similarity",
    "Top-1": "top1_similarity",
}

BASELINES = {
    "all_candidate": "all_candidate_average_similarity",
    "random100": "random100_average_similarity",
}


def summarize(values: pd.Series, name: str) -> dict[str, float | str]:
    arr = values.to_numpy(dtype=float)
    std = float(np.std(arr, ddof=1))
    return {
        "difference": name,
        "mean": float(np.mean(arr)),
        "std": std,
        "cohens_d_paired": float(np.mean(arr) / std) if std > 0 else np.nan,
        "min": float(np.min(arr)),
        "p01": float(np.percentile(arr, 1)),
        "p05": float(np.percentile(arr, 5)),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "positive_ratio": float(np.mean(arr > 0)),
        "ratio_ge_0_10": float(np.mean(arr >= 0.10)),
        "ratio_ge_0_20": float(np.mean(arr >= 0.20)),
        "ratio_ge_0_30": float(np.mean(arr >= 0.30)),
    }


def build_difference_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    diff_df = df[
        [
            "deprecated",
            "replacement",
            "rank_of_replacement",
            "groundtruth_similarity",
            "all_candidate_average_similarity",
            "random100_average_similarity",
            *[column for column in METHOD_COLUMNS.values() if column != "groundtruth_similarity"],
        ]
    ].copy()

    summary_rows: list[dict[str, float | str]] = []
    for baseline_name, baseline_column in BASELINES.items():
        for method_name, method_column in METHOD_COLUMNS.items():
            diff_column = f"{method_column}_minus_{baseline_name}"
            diff_df[diff_column] = df[method_column] - df[baseline_column]
            summary_rows.append(summarize(diff_df[diff_column], diff_column))

    for top_name in ["top100", "top50", "top20", "top10", "top5", "top3", "top1"]:
        method_column = "top1_similarity" if top_name == "top1" else f"{top_name}_average_similarity"
        diff_column = f"{method_column}_minus_groundtruth"
        diff_df[diff_column] = df[method_column] - df["groundtruth_similarity"]
        summary_rows.append(summarize(diff_df[diff_column], diff_column))

    diff_df.to_csv(PAIR_OUT_CSV, index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_OUT_CSV, index=False)
    return diff_df, summary_df


def plot_difference_distribution(diff_df: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 13,
            "axes.linewidth": 1.0,
            "savefig.dpi": 600,
        }
    )

    labels = [
        "Ground\ntruth",
        "Top-100\navg.",
        "Top-50\navg.",
        "Top-20\navg.",
        "Top-10\navg.",
        "Top-5\navg.",
        "Top-3\navg.",
        "Top-1",
    ]
    columns = [
        "groundtruth_similarity_minus_all_candidate",
        "top100_average_similarity_minus_all_candidate",
        "top50_average_similarity_minus_all_candidate",
        "top20_average_similarity_minus_all_candidate",
        "top10_average_similarity_minus_all_candidate",
        "top5_average_similarity_minus_all_candidate",
        "top3_average_similarity_minus_all_candidate",
        "top1_similarity_minus_all_candidate",
    ]
    data = [diff_df[column].to_numpy(dtype=float) for column in columns]
    means = np.array([np.mean(values) for values in data])
    stds = np.array([np.std(values, ddof=1) for values in data])
    medians = np.array([np.median(values) for values in data])
    x_positions = np.arange(1, len(data) + 1)

    fig, (ax_box, ax_cdf) = plt.subplots(
        1,
        2,
        figsize=(13.6, 5.8),
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    box = ax_box.boxplot(
        data,
        tick_labels=labels,
        patch_artist=True,
        showfliers=False,
        widths=0.62,
        medianprops={"color": "#111111", "linewidth": 1.5},
        boxprops={"linewidth": 1.0},
        whiskerprops={"linewidth": 1.0},
        capprops={"linewidth": 1.0},
    )
    colors = ["#4C78A8", "#C6DBEF", "#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#08519C", "#08306B"]
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(1.0)

    ax_box.errorbar(
        x_positions,
        means,
        yerr=stds,
        fmt="D",
        color="#111111",
        ecolor="#111111",
        elinewidth=1.4,
        capsize=4,
        markersize=4.5,
        label="Mean +/- SD",
        zorder=4,
    )

    y_min = min(0.0, np.min([np.percentile(values, 1) for values in data])) - 0.035
    y_max = float(np.max(means + stds)) + 0.12
    ax_box.set_ylim(y_min, y_max)
    for x, mean, std, median in zip(x_positions, means, stds, medians):
        ax_box.text(
            x,
            mean + std + 0.022,
            f"{mean:.3f}\n+/-{std:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#111111",
        )
        ax_box.text(
            x,
            median - 0.018,
            f"{median:.3f}",
            ha="center",
            va="top",
            fontsize=8,
            color="#111111",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 1.0},
        )

    ax_box.axhline(0, color="#4d4d4d", linewidth=1.0, linestyle="--")
    ax_box.set_ylabel("Similarity minus all-candidate average")
    ax_box.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax_box.tick_params(axis="x", rotation=20)
    ax_box.legend(frameon=False, fontsize=10, loc="upper left")

    cdf_columns = [
        ("Ground truth", "groundtruth_similarity_minus_all_candidate", "#4C78A8"),
        ("Top-100 avg.", "top100_average_similarity_minus_all_candidate", "#9ECAE1"),
        ("Top-20 avg.", "top20_average_similarity_minus_all_candidate", "#4292C6"),
        ("Top-5 avg.", "top5_average_similarity_minus_all_candidate", "#2171B5"),
        ("Top-1", "top1_similarity_minus_all_candidate", "#08306B"),
    ]
    for label, column, color in cdf_columns:
        sorted_values = np.sort(diff_df[column].to_numpy(dtype=float))
        y = np.linspace(0, 1, len(sorted_values), endpoint=True)
        ax_cdf.plot(sorted_values, y, label=label, color=color, linewidth=2.0)

    ax_cdf.axvline(0, color="#4d4d4d", linewidth=1.0, linestyle="--")
    ax_cdf.set_xlabel("Similarity minus all-candidate average")
    ax_cdf.set_ylabel("Cumulative proportion")
    ax_cdf.grid(color="#d9d9d9", linewidth=0.7)
    ax_cdf.legend(frameon=False, fontsize=11, loc="lower right")

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=600)
    fig.savefig(OUT_EPS, format="eps", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    pair_df, summary = build_difference_tables()
    plot_difference_distribution(pair_df)
    print(f"Wrote {PAIR_OUT_CSV}")
    print(f"Wrote {SUMMARY_OUT_CSV}")
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_EPS}")
    print("\nKey differences against all-candidate average")
    keep = summary[summary["difference"].str.endswith("_minus_all_candidate")]
    keep = keep[["difference", "mean", "median", "p25", "p75", "p90", "positive_ratio"]]
    print(keep.to_string(index=False))
