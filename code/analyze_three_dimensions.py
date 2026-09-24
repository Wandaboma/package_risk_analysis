#!/usr/bin/env python3
"""
Visualize the three criticality dimensions and compare aggregation methods.

The rank directions and input columns intentionally match combine_metrics.py.
Outputs are written to result/three_dimension_analysis by default.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT_DIR / "result"
GRAPH_DIR = ROOT_DIR / "graph"

DEFAULT_IMPORTANCE_CSV = RESULT_DIR / "all_crates_importance_processed.csv"
DEFAULT_REPLACEMENT_CSV = RESULT_DIR / "crate_replacement_metric.csv"
DEFAULT_ACTIVITY_CSV = RESULT_DIR / "activity_prediction.csv"
DEFAULT_OUTPUT_DIR = RESULT_DIR / "three_dimension_analysis"
DEFAULT_RAW_PLOT_OUTPUT_DIR = GRAPH_DIR / "three_dimension_raw_values"
DEFAULT_RAW_SAMPLE_SIZE = 13035

IMPORTANCE_COL = "importance_with_download_portion"
REPLACEMENT_COL = "replacement_metric"
ACTIVITY_COL = "activity_probability"

DIMENSION_COLUMNS = {
    "importance": "dimension_importance",
    "maintenance risk": "dimension_maintenance_risk",
    "irreplaceability": "dimension_irreplaceability",
}

METHOD_COLUMNS = {
    "rank_sum": "aggregate_rank_sum",
    "arithmetic_mean": "aggregate_arithmetic_mean",
    "geometric_mean": "aggregate_geometric_mean",
    "minimum": "aggregate_minimum",
    "maximum": "aggregate_maximum",
    "raw_value_sum": "aggregate_raw_value_sum",
}

METHOD_LABELS = {
    "rank_sum": "Rank sum",
    "arithmetic_mean": "Rank arithmetic mean",
    "geometric_mean": "Rank geometric mean",
    "minimum": "Rank minimum",
    "maximum": "Rank maximum",
    "raw_value_sum": "Raw-value sum",
}

METHOD_FORMULAS = {
    "rank_sum": "C + Q + R",
    "arithmetic_mean": "(C + Q + R) / 3",
    "geometric_mean": "(C * Q * R)^(1/3)",
    "minimum": "min(C, Q, R)",
    "maximum": "max(C, Q, R)",
    "raw_value_sum": "c + (1 - q) + (1 - r)",
}

METHOD_INTERPRETATIONS = {
    "rank_sum": "Fully compensatory additive rank score",
    "arithmetic_mean": "Same ordering as rank sum",
    "geometric_mean": "Penalizes imbalance across all dimensions",
    "minimum": "Strict bottleneck; requires all dimensions to rank highly",
    "maximum": "Permissive; one high dimension can dominate",
    "raw_value_sum": "Additive raw score; sensitive to raw distributions",
}

COLORS = {
    "importance": "#176B87",
    "maintenance risk": "#C14924",
    "irreplaceability": "#4D7C3A",
    "rank_sum": "#005A9C",
    "geometric_mean": "#009E73",
    "minimum": "#D55E00",
    "maximum": "#E69F00",
    "raw_value_sum": "#CC79A7",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize importance, maintenance risk, and irreplaceability, then "
            "compare raw-sum, arithmetic-mean, geometric-mean, and minimum aggregation."
        )
    )
    parser.add_argument("--importance", default=str(DEFAULT_IMPORTANCE_CSV))
    parser.add_argument("--replacement", default=str(DEFAULT_REPLACEMENT_CSV))
    parser.add_argument("--activity", default=str(DEFAULT_ACTIVITY_CSV))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--raw-plot-output-dir",
        default=str(DEFAULT_RAW_PLOT_OUTPUT_DIR),
        help=(
            "Independent output directory for the three raw-value figures. "
            f"Default: {DEFAULT_RAW_PLOT_OUTPUT_DIR}."
        ),
    )
    parser.add_argument(
        "--raw-sample-size",
        type=int,
        default=DEFAULT_RAW_SAMPLE_SIZE,
        help=f"Random sample size for raw-value figures. Default: {DEFAULT_RAW_SAMPLE_SIZE}.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
        help="Top-k set used for overlap comparisons. Default: 100.",
    )
    parser.add_argument(
        "--max-scatter",
        type=int,
        default=30000,
        help="Maximum points drawn in scatter plots. Default: 30000.",
    )
    return parser.parse_args()


def normalize_crate_name(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def load_dimension(
    path: str | Path,
    value_column: str,
    source_name: str,
) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["crate_name", value_column])
    frame = frame.dropna(subset=["crate_name"]).copy()
    frame["crate_name"] = normalize_crate_name(frame["crate_name"])
    frame = frame[frame["crate_name"].ne("")].copy()
    frame[value_column] = pd.to_numeric(frame[value_column], errors="coerce")

    duplicate_count = int(frame["crate_name"].duplicated().sum())
    if duplicate_count:
        raise ValueError(
            f"{source_name} contains {duplicate_count} duplicate normalized crate names; "
            "aggregation would create a many-to-many join."
        )

    return frame


def load_and_merge(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, int]]:
    importance = load_dimension(args.importance, IMPORTANCE_COL, "Importance CSV")
    replacement = load_dimension(args.replacement, REPLACEMENT_COL, "Replacement CSV")
    activity = load_dimension(args.activity, ACTIVITY_COL, "Activity CSV")

    source_counts = {
        "importance": len(importance),
        "replacement": len(replacement),
        "activity": len(activity),
    }

    frame = importance.merge(replacement, on="crate_name", how="inner")
    frame = frame.merge(activity, on="crate_name", how="inner")
    before_drop = len(frame)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(
        subset=[IMPORTANCE_COL, REPLACEMENT_COL, ACTIVITY_COL]
    )
    source_counts["joined_before_drop"] = before_drop
    source_counts["joined_complete"] = len(frame)

    if frame.empty:
        raise ValueError("No crates have complete values in all three input files.")

    return frame.reset_index(drop=True), source_counts


def compute_dimensions_and_aggregates(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    crate_count = len(result)

    result["rank_importance"] = rankdata(result[IMPORTANCE_COL], method="average")
    result["rank_maintenance_risk"] = rankdata(
        -result[ACTIVITY_COL], method="average"
    )
    result["rank_irreplaceability"] = rankdata(
        -result[REPLACEMENT_COL], method="average"
    )

    result["dimension_importance"] = result["rank_importance"] / crate_count
    result["dimension_maintenance_risk"] = (
        result["rank_maintenance_risk"] / crate_count
    )
    result["dimension_irreplaceability"] = (
        result["rank_irreplaceability"] / crate_count
    )

    result["oriented_raw_importance"] = result[IMPORTANCE_COL]
    result["oriented_raw_maintenance_risk"] = 1.0 - result[ACTIVITY_COL]
    result["oriented_raw_irreplaceability"] = 1.0 - result[REPLACEMENT_COL]

    rank_columns = [
        "rank_importance",
        "rank_maintenance_risk",
        "rank_irreplaceability",
    ]
    rank_values = result[rank_columns].to_numpy(dtype=float)

    result["aggregate_rank_sum"] = rank_values.sum(axis=1)
    result["aggregate_arithmetic_mean"] = rank_values.mean(axis=1)
    result["aggregate_geometric_mean"] = np.prod(rank_values, axis=1) ** (1.0 / 3.0)
    result["aggregate_minimum"] = rank_values.min(axis=1)
    result["aggregate_maximum"] = rank_values.max(axis=1)
    result["aggregate_raw_value_sum"] = result[
        [
            "oriented_raw_importance",
            "oriented_raw_maintenance_risk",
            "oriented_raw_irreplaceability",
        ]
    ].sum(axis=1)

    result["score_rank_sum"] = result["aggregate_rank_sum"] / (3.0 * crate_count)
    result["score_arithmetic_mean"] = (
        result["aggregate_arithmetic_mean"] / crate_count
    )
    result["score_geometric_mean"] = (
        result["aggregate_geometric_mean"] / crate_count
    )
    result["score_minimum"] = result["aggregate_minimum"] / crate_count
    result["score_maximum"] = result["aggregate_maximum"] / crate_count
    result["score_raw_value_sum"] = result["aggregate_raw_value_sum"] / 3.0

    for method, aggregate_column in METHOD_COLUMNS.items():
        result[f"final_rank_{method}"] = rankdata(
            -result[aggregate_column], method="average"
        )

    dimension_sum = result[list(DIMENSION_COLUMNS.values())].sum(axis=1)
    for label, column in DIMENSION_COLUMNS.items():
        result[f"relative_share_{label.replace(' ', '_')}"] = (
            result[column] / dimension_sum
        )

    return result


def sample_frame(frame: pd.DataFrame, maximum: int) -> pd.DataFrame:
    if maximum <= 0 or len(frame) <= maximum:
        return frame
    return frame.sample(n=maximum, random_state=20260820)


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def save_raw_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.eps", format="eps", bbox_inches="tight")
    plt.close(fig)


def save_aggregation_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.eps", format="eps", bbox_inches="tight")
    plt.close(fig)


def sample_raw_dimensions(frame: pd.DataFrame, sample_size: int) -> pd.DataFrame:
    if sample_size <= 0:
        raise ValueError("--raw-sample-size must be positive.")
    if sample_size > len(frame):
        raise ValueError(
            f"Cannot sample {sample_size:,} crates from {len(frame):,} joined crates."
        )
    return frame.sample(n=sample_size, random_state=20260820)


def plot_raw_dimension_distributions(frame: pd.DataFrame, output_dir: Path) -> None:
    specifications = [
        (
            "Criticality",
            IMPORTANCE_COL,
            COLORS["importance"],
            "raw_importance_distribution",
        ),
        (
            "Maintenance Status",
            ACTIVITY_COL,
            COLORS["maintenance risk"],
            "raw_activity_probability_distribution",
        ),
        (
            "Replaceability",
            REPLACEMENT_COL,
            COLORS["irreplaceability"],
            "raw_replacement_metric_distribution",
        ),
    ]

    for label, column, color, filename in specifications:
        values = frame[column].to_numpy(dtype=float)
        q25, median, q75 = np.percentile(values, [25, 50, 75])
        percentage_weights = np.full(len(values), 100.0 / len(values))

        fig, axis = plt.subplots(figsize=(8.5, 5.5))
        axis.hist(
            values,
            bins=80,
            weights=percentage_weights,
            color=color,
            edgecolor="white",
            linewidth=0.35,
        )
        axis.axvline(
            q25,
            color="#666666",
            linestyle=":",
            linewidth=1.2,
            label="Interquartile range",
        )
        axis.axvline(q75, color="#666666", linestyle=":", linewidth=1.2)
        axis.axvline(
            median,
            color="#222222",
            linestyle="--",
            linewidth=1.6,
            label=f"Median = {median:.4f}",
        )
        axis.set_title(f"{label} Distribution", fontsize=18, pad=12)
        axis.set_xlabel(label, fontsize=16)
        axis.set_ylabel("Percentage per Bin", fontsize=16)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        axis.tick_params(axis="both", labelsize=14)
        axis.grid(axis="y", color="#DDDDDD", linewidth=0.8)
        axis.legend(frameon=False, loc="upper right", fontsize=13)
        fig.tight_layout()
        save_raw_figure(fig, output_dir, filename)


def plot_relative_distributions(frame: pd.DataFrame, output_dir: Path) -> None:
    oriented_columns = {
        "importance": "oriented_raw_importance",
        "maintenance risk": "oriented_raw_maintenance_risk",
        "irreplaceability": "oriented_raw_irreplaceability",
    }
    all_values = np.concatenate(
        [frame[column].to_numpy(dtype=float) for column in oriented_columns.values()]
    )
    lower, upper = np.nanpercentile(all_values, [0.1, 99.9])
    if lower == upper:
        lower, upper = float(np.nanmin(all_values)), float(np.nanmax(all_values) + 1.0)
    bins = np.linspace(lower, upper, 81)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for label, column in oriented_columns.items():
        values = frame[column].to_numpy(dtype=float)
        axes[0].hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2.0,
            color=COLORS[label],
            label=label.title(),
        )

        sorted_values = np.sort(values)
        cumulative = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
        axes[1].plot(
            sorted_values,
            cumulative,
            linewidth=2.0,
            color=COLORS[label],
            label=label.title(),
        )

    axes[0].set_title("Criticality-oriented raw distributions")
    axes[0].set_xlabel("Oriented raw value (higher = more critical)")
    axes[0].set_ylabel("Density")
    axes[0].set_xlim(lower, upper)
    axes[0].legend(frameon=False)

    axes[1].set_title("Empirical cumulative distributions")
    axes[1].set_xlabel("Oriented raw value (higher = more critical)")
    axes[1].set_ylabel("Cumulative proportion")
    axes[1].set_xlim(lower, upper)
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend(frameon=False)

    for axis in axes:
        axis.grid(alpha=0.18)
    fig.suptitle(
        "Relative distributions of importance, maintenance risk, and irreplaceability",
        fontsize=13,
    )
    fig.tight_layout()
    save_figure(fig, output_dir, "relative_dimension_distributions")


def draw_ternary_grid(axis: plt.Axes) -> None:
    height = np.sqrt(3.0) / 2.0
    triangle_x = [0.0, 1.0, 0.5, 0.0]
    triangle_y = [0.0, 0.0, height, 0.0]
    axis.plot(triangle_x, triangle_y, color="#333333", linewidth=1.2)

    for share in (0.2, 0.4, 0.6, 0.8):
        axis.plot(
            [0.5 * share, 1.0 - 0.5 * share],
            [height * share, height * share],
            color="#D7D7D7",
            linewidth=0.7,
        )
        axis.plot(
            [0.5 * (1.0 - share), 1.0 - share],
            [height * (1.0 - share), 0.0],
            color="#D7D7D7",
            linewidth=0.7,
        )
        axis.plot(
            [share, 0.5 + 0.5 * share],
            [0.0, height * (1.0 - share)],
            color="#D7D7D7",
            linewidth=0.7,
        )

    axis.text(0.5, height + 0.045, "Importance", ha="center", va="bottom")
    axis.text(-0.035, -0.035, "Maintenance risk", ha="left", va="top")
    axis.text(1.035, -0.035, "Irreplaceability", ha="right", va="top")
    axis.set_xlim(-0.06, 1.06)
    axis.set_ylim(-0.07, height + 0.09)
    axis.set_aspect("equal")
    axis.axis("off")


def plot_dimension_balance(
    frame: pd.DataFrame,
    output_dir: Path,
    max_scatter: int,
) -> None:
    plotted = sample_frame(frame, max_scatter)
    importance = plotted["relative_share_importance"].to_numpy()
    maintenance = plotted["relative_share_maintenance_risk"].to_numpy()
    irreplaceability = plotted["relative_share_irreplaceability"].to_numpy()

    height = np.sqrt(3.0) / 2.0
    x_values = 0.5 * importance + irreplaceability
    y_values = height * importance

    fig, axis = plt.subplots(figsize=(8.2, 7.2))
    draw_ternary_grid(axis)
    points = axis.scatter(
        x_values,
        y_values,
        c=plotted["score_geometric_mean"],
        cmap="viridis",
        s=7,
        alpha=0.25,
        linewidths=0,
        rasterized=True,
    )
    colorbar = fig.colorbar(points, ax=axis, fraction=0.04, pad=0.03)
    colorbar.set_label("Geometric-mean criticality score")
    axis.set_title(
        "Per-crate balance among the three ranked dimensions\n"
        f"({len(plotted):,} of {len(frame):,} crates shown)"
    )
    fig.tight_layout()
    save_figure(fig, output_dir, "three_dimension_balance")


def common_scale_rank(rank_series: pd.Series, crate_count: int) -> pd.Series:
    if crate_count == 1:
        return pd.Series(np.ones(1), index=rank_series.index)
    return 1.0 - (rank_series - 1.0) / (crate_count - 1.0)


def plot_aggregation_comparison(
    frame: pd.DataFrame,
    output_dir: Path,
    max_scatter: int,
) -> None:
    distribution_fig, distribution_axis = plt.subplots(figsize=(9.5, 7))
    bins = np.linspace(0.0, 1.0, 81)
    percentage_weights = np.full(len(frame), 100.0 / len(frame))
    distribution_axis.hist(
        frame["score_rank_sum"],
        bins=bins,
        weights=percentage_weights,
        histtype="step",
        linewidth=2.2,
        color=COLORS["rank_sum"],
        label="Rank sum / arithmetic mean",
    )
    for method in ("geometric_mean", "minimum", "maximum", "raw_value_sum"):
        distribution_axis.hist(
            frame[f"score_{method}"],
            bins=bins,
            weights=percentage_weights,
            histtype="step",
            linewidth=2.0,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
    distribution_axis.set_title(
        "Normalized Aggregation-Score Distributions", fontsize=20, pad=12
    )
    distribution_axis.set_xlabel("Score (Higher = More Critical)", fontsize=18)
    distribution_axis.set_ylabel("Percentage per Bin", fontsize=18)
    distribution_axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    distribution_axis.tick_params(axis="both", labelsize=16)
    distribution_axis.legend(frameon=False, fontsize=15, loc="upper right")
    distribution_axis.grid(color="#DDDDDD", linewidth=0.8)
    distribution_fig.tight_layout(pad=1.5)
    save_aggregation_figure(
        distribution_fig,
        output_dir,
        "aggregation_score_distributions",
    )

    ranking_fig, ranking_axis = plt.subplots(figsize=(9.5, 7))
    plotted = sample_frame(frame, max_scatter)
    crate_count = len(frame)
    sum_order = common_scale_rank(plotted["final_rank_rank_sum"], crate_count)
    for method, marker in (
        ("geometric_mean", "o"),
        ("minimum", "x"),
        ("maximum", "+"),
        ("raw_value_sum", "."),
    ):
        method_order = common_scale_rank(
            plotted[f"final_rank_{method}"], crate_count
        )
        correlation = spearmanr(
            frame["aggregate_rank_sum"], frame[METHOD_COLUMNS[method]]
        ).statistic
        ranking_axis.scatter(
            sum_order,
            method_order,
            s=5,
            marker=marker,
            linewidths=0.4,
            color=COLORS[method],
            label=f"{METHOD_LABELS[method]} ($rho$={correlation:.3f})",
            rasterized=True,
        )
    ranking_axis.plot(
        [0, 1], [0, 1], linestyle="--", color="#444444", linewidth=1.5
    )
    ranking_axis.set_title("Ranking Relative to Rank Sum", fontsize=20, pad=12)
    ranking_axis.set_xlabel("Rank-Sum Ranking Percentile", fontsize=18)
    ranking_axis.set_ylabel("Alternative-Method Ranking Percentile", fontsize=18)
    ranking_axis.set_xlim(0.0, 1.0)
    ranking_axis.set_ylim(0.0, 1.0)
    ranking_axis.tick_params(axis="both", labelsize=16)
    legend = ranking_axis.legend(
        loc="upper left",
        fontsize=13,
        frameon=True,
        facecolor="white",
        edgecolor="#222222",
        framealpha=1.0,
        fancybox=False,
        borderpad=0.5,
        labelspacing=0.4,
        handlelength=1.5,
        markerscale=2.0,
    )
    legend.get_frame().set_linewidth(1.4)
    legend.set_zorder(10)
    for text in legend.get_texts():
        text.set_fontweight("bold")
    ranking_axis.grid(color="#DDDDDD", linewidth=0.8)
    ranking_fig.tight_layout(pad=1.5)
    save_aggregation_figure(
        ranking_fig,
        output_dir,
        "aggregation_ranking_comparison",
    )


def build_pairwise_spearman(frame: pd.DataFrame) -> pd.DataFrame:
    method_values = pd.DataFrame(
        {
            METHOD_LABELS[method]: frame[column]
            for method, column in METHOD_COLUMNS.items()
        }
    )
    return method_values.corr(method="spearman")


def top_k_sets(frame: pd.DataFrame, top_k: int) -> dict[str, set[str]]:
    effective_k = min(max(top_k, 1), len(frame))
    return {
        method: set(
            frame.nsmallest(effective_k, f"final_rank_{method}")["crate_name"]
        )
        for method in METHOD_COLUMNS
    }


def build_top_k_overlap(frame: pd.DataFrame, top_k: int) -> pd.DataFrame:
    sets = top_k_sets(frame, top_k)
    effective_k = min(max(top_k, 1), len(frame))
    return pd.DataFrame(
        {
            METHOD_LABELS[left]: {
                METHOD_LABELS[right]: len(sets[left] & sets[right]) / effective_k
                for right in METHOD_COLUMNS
            }
            for left in METHOD_COLUMNS
        }
    )


def build_method_summary(frame: pd.DataFrame, top_k: int) -> pd.DataFrame:
    sum_ranks = frame["final_rank_rank_sum"]
    sets = top_k_sets(frame, top_k)
    effective_k = min(max(top_k, 1), len(frame))
    rows = []

    for method, aggregate_column in METHOD_COLUMNS.items():
        values = frame[aggregate_column]
        rank_shift = (frame[f"final_rank_{method}"] - sum_ranks).abs()
        rows.append(
            {
                "method": METHOD_LABELS[method],
                "formula": METHOD_FORMULAS[method],
                "interpretation": METHOD_INTERPRETATIONS[method],
                "mean_normalized_score": frame[f"score_{method}"].mean(),
                "median_normalized_score": frame[f"score_{method}"].median(),
                "spearman_vs_rank_sum": spearmanr(
                    frame["aggregate_rank_sum"], values
                ).statistic,
                "mean_absolute_rank_shift": rank_shift.mean(),
                "max_absolute_rank_shift": rank_shift.max(),
                f"top_{effective_k}_overlap_with_rank_sum": (
                    len(sets["rank_sum"] & sets[method]) / effective_k
                ),
            }
        )

    return pd.DataFrame(rows)


def build_dimension_summary(frame: pd.DataFrame) -> pd.DataFrame:
    oriented_columns = {
        "Importance": "oriented_raw_importance",
        "Maintenance risk (1 - activity probability)": (
            "oriented_raw_maintenance_risk"
        ),
        "Irreplaceability (1 - replacement metric)": (
            "oriented_raw_irreplaceability"
        ),
    }
    rows = []
    for label, column in oriented_columns.items():
        values = frame[column]
        rows.append(
            {
                "dimension": label,
                "min": values.min(),
                "q25": values.quantile(0.25),
                "median": values.median(),
                "q75": values.quantile(0.75),
                "max": values.max(),
            }
        )
    return pd.DataFrame(rows)


def build_top_rank_comparison(frame: pd.DataFrame, top_k: int) -> pd.DataFrame:
    sets = top_k_sets(frame, top_k)
    union = set().union(*sets.values())
    columns = [
        "crate_name",
        IMPORTANCE_COL,
        ACTIVITY_COL,
        REPLACEMENT_COL,
        "rank_importance",
        "rank_maintenance_risk",
        "rank_irreplaceability",
        *[f"final_rank_{method}" for method in METHOD_COLUMNS],
    ]
    result = frame[frame["crate_name"].isin(union)][columns].copy()
    result["best_final_rank"] = result[
        [f"final_rank_{method}" for method in METHOD_COLUMNS]
    ].min(axis=1)
    return result.sort_values(["best_final_rank", "crate_name"])


def markdown_table(frame: pd.DataFrame, decimals: int = 4) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        formatted = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                formatted.append(f"{value:.{decimals}f}")
            else:
                formatted.append(str(value))
        lines.append("| " + " | ".join(formatted) + " |")
    return "\n".join(lines)


def write_report(
    output_dir: Path,
    frame: pd.DataFrame,
    source_counts: dict[str, int],
    method_summary: pd.DataFrame,
    dimension_summary: pd.DataFrame,
    top_k: int,
) -> None:
    effective_k = min(max(top_k, 1), len(frame))
    arithmetic = method_summary.loc[
        method_summary["method"] == "Rank arithmetic mean"
    ].iloc[0]
    geometric = method_summary.loc[
        method_summary["method"] == "Rank geometric mean"
    ].iloc[0]
    minimum = method_summary.loc[method_summary["method"] == "Rank minimum"].iloc[0]
    maximum = method_summary.loc[method_summary["method"] == "Rank maximum"].iloc[0]
    raw_value_sum = method_summary.loc[
        method_summary["method"] == "Raw-value sum"
    ].iloc[0]

    report = f"""# Three-Dimensional Metric Demonstration

## Provenance

The scalar is constructed in `code/combine_metrics.py` from these three data files:

| Dimension | Input file | Input column | Criticality direction | Source rows |
| --- | --- | --- | --- | ---: |
| Importance | `result/all_crates_importance_processed.csv` | `{IMPORTANCE_COL}` | Higher is more critical | {source_counts['importance']:,} |
| Maintenance risk | `result/activity_prediction.csv` | `{ACTIVITY_COL}` | Lower activity probability is more critical | {source_counts['activity']:,} |
| Irreplaceability | `result/crate_replacement_metric.csv` | `{REPLACEMENT_COL}` | Lower replacement metric is more critical | {source_counts['replacement']:,} |

The inner join contains {source_counts['joined_before_drop']:,} crates, of which
{source_counts['joined_complete']:,} have three finite values. The analysis uses the same
average-tie rank convention as `combine_metrics.py`: rank 1 is least critical and rank N
is most critical.

## Relative distributions

Three standalone figures show each input without transformation:
`raw_importance_distribution.png`, `raw_activity_probability_distribution.png`, and
`raw_replacement_metric_distribution.png`. These preserve the native CSV values and mark
the median and interquartile range. Importance increases with criticality, whereas lower
activity probability and lower replacement metric indicate greater criticality.

`relative_dimension_distributions.png` compares the three raw values after orienting them
so higher always means more critical: importance, `1 - activity_probability`, and
`1 - replacement_metric`. `three_dimension_balance.png` is a ternary view of each crate's
relative ranked contribution from the three dimensions. Points near the center are balanced;
points near a vertex are dominated by that dimension.

{markdown_table(dimension_summary)}

## Aggregation comparison

Let $C$, $Q$, and $R$ denote the equally weighted, direction-aligned ranks of
criticality, maintenance risk, and irreplaceability. Higher values always indicate greater
concern. Let lowercase $c$, $q$, and $r$ denote the raw criticality, maintenance-status,
and replaceability values. The compared definitions are:

- Rank sum: $S = C + Q + R$
- Rank arithmetic mean: $A = (C + Q + R) / 3$
- Rank geometric mean: $G = (CQR)^{{1/3}}$
- Rank minimum: $N = \\min(C, Q, R)$
- Rank maximum: $X = \\max(C, Q, R)$
- Direction-aligned raw-value sum: $V = c + (1-q) + (1-r)$

The complements in $V$ are required because lower maintenance status and lower
replaceability indicate greater concern. Without this orientation, the raw terms would have
contradictory meanings.

{markdown_table(method_summary)}

The rank sum and arithmetic mean are not distinct ranking methods: dividing every score by
three is a positive linear transformation. In these data their Spearman correlation is
{arithmetic['spearman_vs_rank_sum']:.4f}, their maximum rank difference is
{arithmetic['max_absolute_rank_shift']:.1f}, and their top-{effective_k} sets are identical.

The geometric mean is less compensatory than the rank sum: one low dimension pulls the score
down multiplicatively. Its correlation with the rank-sum ordering is
{geometric['spearman_vs_rank_sum']:.4f}, and its top-{effective_k} overlap with the rank sum is
{geometric[f'top_{effective_k}_overlap_with_rank_sum']:.1%}. The minimum is the strictest
conjunctive rule because a crate can rank highly only when all three ranks are high. Its
correlation with the rank sum is {minimum['spearman_vs_rank_sum']:.4f}, with top-{effective_k}
overlap {minimum[f'top_{effective_k}_overlap_with_rank_sum']:.1%}. Conversely, the maximum
is permissive because one high rank can dominate; its correlation is
{maximum['spearman_vs_rank_sum']:.4f}, with top-{effective_k} overlap
{maximum[f'top_{effective_k}_overlap_with_rank_sum']:.1%}.

The direction-aligned raw-value sum has correlation
{raw_value_sum['spearman_vs_rank_sum']:.4f} with the rank sum and top-{effective_k} overlap
{raw_value_sum[f'top_{effective_k}_overlap_with_rank_sum']:.1%}. Unlike rank aggregation,
it remains sensitive to the markedly different shapes and dispersions of the raw dimensions.

Thus, the sum/arithmetic mean rewards overall magnitude and permits compensation, the
geometric mean favors balanced multi-dimensional criticality while retaining gradation.
The minimum operationalizes a bottleneck interpretation, the maximum permits single-
dimension dominance, and the raw-value sum is scale- and distribution-sensitive.
`aggregation_score_distributions.png` shows the score distributions, while
`aggregation_ranking_comparison.png` shows the ranking changes.
The CSV tables report pairwise Spearman correlations, top-{effective_k} overlap, summary
statistics, and the crates responsible for ranking changes.
"""
    (output_dir / "reviewer_response.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_plot_output_dir = Path(args.raw_plot_output_dir)
    raw_plot_output_dir.mkdir(parents=True, exist_ok=True)

    frame, source_counts = load_and_merge(args)
    result = compute_dimensions_and_aggregates(frame)

    raw_sample = sample_raw_dimensions(result, args.raw_sample_size)
    plot_raw_dimension_distributions(raw_sample, raw_plot_output_dir)
    plot_relative_distributions(result, output_dir)
    plot_dimension_balance(result, output_dir, args.max_scatter)
    plot_aggregation_comparison(result, output_dir, args.max_scatter)

    spearman = build_pairwise_spearman(result)
    overlap = build_top_k_overlap(result, args.top_k)
    method_summary = build_method_summary(result, args.top_k)
    dimension_summary = build_dimension_summary(result)
    top_comparison = build_top_rank_comparison(result, args.top_k)

    result.to_csv(output_dir / "crate_dimension_aggregation.csv", index=False)
    spearman.to_csv(output_dir / "aggregation_pairwise_spearman.csv")
    overlap.to_csv(output_dir / "aggregation_top_k_overlap.csv")
    method_summary.to_csv(output_dir / "aggregation_method_summary.csv", index=False)
    dimension_summary.to_csv(output_dir / "dimension_distribution_summary.csv", index=False)
    top_comparison.to_csv(output_dir / "top_rank_comparison.csv", index=False)
    write_report(
        output_dir,
        result,
        source_counts,
        method_summary,
        dimension_summary,
        args.top_k,
    )

    print(f"Analyzed {len(result):,} crates with all three dimensions.")
    print(f"Outputs written to: {output_dir}")
    print(method_summary.to_string(index=False))


if __name__ == "__main__":
    main()