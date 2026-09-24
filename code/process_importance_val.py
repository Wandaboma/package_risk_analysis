#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute crate importance with:
1. zero-aware + heavy-tail-aware processing for S_down and S_up
2. zero-aware + heavy-tail-aware processing for downloads
3. final importance:

   importance_value =
       (0.8 * S_down_component + 0.2 * S_up_component)
       * downloads_portion

The script shows visualization graphs with plt.show().
By default, it does NOT save the result CSV.
If you want to save later, pass --output-csv your_output.csv.
"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "result" / "all_crates_importance.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "result" / "all_crates_importance_processed.csv"

def zero_aware_tail_aware_score(
    df: pd.DataFrame,
    source_col: str,
    prefix: str,
    rank_weight: float = 0.5,
    tail_quantile: float = 0.99,
) -> pd.Series:
    """
    Convert a raw non-negative metric into a [0, 1] processed score.

    Rules:
      - raw value <= 0 receives exactly 0
      - positive values are processed only among positive values
      - percentile rank handles heavy-tail robustness
      - log1p + winsorized min-max keeps magnitude information
        but reduces domination by extreme outliers

    score = rank_weight * positive_rank_pct
          + (1 - rank_weight) * log1p_winsorized_norm
    """

    if not 0 <= rank_weight <= 1:
        raise ValueError("rank_weight must be between 0 and 1.")

    if not 0 < tail_quantile <= 1:
        raise ValueError("tail_quantile must be in (0, 1].")

    raw = pd.to_numeric(df[source_col], errors="coerce").fillna(0).clip(lower=0)
    df[source_col] = raw

    positive_mask = raw > 0

    df[f"{prefix}_has_positive"] = positive_mask.astype(int)
    df[f"{prefix}_positive_rank_pct"] = 0.0
    df[f"{prefix}_log1p"] = 0.0
    df[f"{prefix}_log1p_winsorized"] = 0.0
    df[f"{prefix}_log1p_winsorized_norm"] = 0.0
    df[f"{prefix}_component"] = 0.0

    if positive_mask.sum() == 0:
        return df[f"{prefix}_component"]

    positive_values = raw.loc[positive_mask]

    positive_rank_pct = positive_values.rank(
        method="average",
        ascending=True,
        pct=True,
    )

    positive_log = np.log1p(positive_values)
    cap_value = positive_log.quantile(tail_quantile)
    positive_log_winsorized = positive_log.clip(upper=cap_value)

    log_min = positive_log_winsorized.min()
    log_max = positive_log_winsorized.max()

    if log_max > log_min:
        positive_log_norm = (
            positive_log_winsorized - log_min
        ) / (log_max - log_min)
    else:
        positive_log_norm = pd.Series(
            1.0,
            index=positive_log_winsorized.index,
        )

    df.loc[positive_mask, f"{prefix}_positive_rank_pct"] = positive_rank_pct
    df.loc[positive_mask, f"{prefix}_log1p"] = positive_log
    df.loc[positive_mask, f"{prefix}_log1p_winsorized"] = positive_log_winsorized
    df.loc[positive_mask, f"{prefix}_log1p_winsorized_norm"] = positive_log_norm

    df.loc[positive_mask, f"{prefix}_component"] = (
        float(rank_weight) * df.loc[positive_mask, f"{prefix}_positive_rank_pct"]
        + (1.0 - float(rank_weight)) * df.loc[
            positive_mask,
            f"{prefix}_log1p_winsorized_norm",
        ]
    )

    return df[f"{prefix}_component"]


def print_distribution_summary(df: pd.DataFrame, cols: list[str]) -> None:
    """
    Print simple diagnostics to decide whether each metric is long-tailed.
    """

    rows = []

    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)
        positive = s[s > 0]

        if len(positive) == 0:
            rows.append({
                "metric": col,
                "rows": len(s),
                "zero_count": int((s == 0).sum()),
                "zero_pct": float((s == 0).mean()),
                "positive_count": 0,
                "positive_median": np.nan,
                "positive_p95": np.nan,
                "positive_p99": np.nan,
                "positive_max": np.nan,
                "max_over_p99": np.nan,
                "max_over_median": np.nan,
            })
            continue

        p99 = positive.quantile(0.99)
        median = positive.median()

        rows.append({
            "metric": col,
            "rows": len(s),
            "zero_count": int((s == 0).sum()),
            "zero_pct": float((s == 0).mean()),
            "positive_count": int(len(positive)),
            "positive_median": float(median),
            "positive_p95": float(positive.quantile(0.95)),
            "positive_p99": float(p99),
            "positive_max": float(positive.max()),
            "max_over_p99": float(positive.max() / p99) if p99 > 0 else np.nan,
            "max_over_median": float(positive.max() / median) if median > 0 else np.nan,
        })

    summary = pd.DataFrame(rows)

    print("\nDistribution summary:")
    print(summary.to_string(index=False))

    print("\nLong-tail note:")
    for _, row in summary.iterrows():
        metric = row["metric"]
        max_over_p99 = row["max_over_p99"]
        max_over_median = row["max_over_median"]

        if pd.isna(max_over_p99):
            print(f"- {metric}: no positive values.")
        elif max_over_p99 > 10 or max_over_median > 100:
            print(
                f"- {metric}: clearly long-tailed "
                f"(max/p99={max_over_p99:.2f}, max/median={max_over_median:.2f})."
            )
        else:
            print(
                f"- {metric}: not extremely long-tailed, but still processed consistently "
                f"(max/p99={max_over_p99:.2f}, max/median={max_over_median:.2f})."
            )


def plot_positive_log_distribution(df: pd.DataFrame, col: str) -> None:
    """
    Show log1p distribution for positive values only.
    This does not save the graph.
    """

    s = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)
    positive = s[s > 0]

    if len(positive) == 0:
        print(f"Skip plot for {col}: no positive values.")
        return

    plt.figure(figsize=(9, 5))
    plt.hist(np.log1p(positive), bins=80)
    plt.title(f"log1p distribution of positive {col}")
    plt.xlabel(f"log1p({col})")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()


def plot_processed_vs_raw(df: pd.DataFrame, raw_col: str, processed_col: str) -> None:
    """
    Show how the raw positive value maps into the processed score.
    This does not save the graph.
    """

    raw = pd.to_numeric(df[raw_col], errors="coerce").fillna(0).clip(lower=0)
    processed = pd.to_numeric(df[processed_col], errors="coerce").fillna(0)

    positive_mask = raw > 0

    if positive_mask.sum() == 0:
        print(f"Skip plot for {raw_col}: no positive values.")
        return

    plt.figure(figsize=(9, 5))
    plt.scatter(np.log1p(raw.loc[positive_mask]), processed.loc[positive_mask], s=4, alpha=0.25)
    plt.title(f"Processed score vs log1p raw value: {raw_col}")
    plt.xlabel(f"log1p({raw_col})")
    plt.ylabel(processed_col)
    plt.tight_layout()
    plt.show()


def plot_top_crates(df: pd.DataFrame, score_col: str, name_col: str = "crate_name", top_k: int = 20) -> None:
    """
    Show top-k crates by final importance.
    This does not save the graph.
    """

    if name_col not in df.columns:
        print(f"Skip top crates plot: missing column {name_col}.")
        return

    top = df.nlargest(top_k, score_col).copy()
    top = top.sort_values(score_col, ascending=True)

    plt.figure(figsize=(10, 7))
    plt.barh(top[name_col].astype(str), top[score_col])
    plt.title(f"Top {top_k} crates by {score_col}")
    plt.xlabel(score_col)
    plt.ylabel(name_col)
    plt.tight_layout()
    plt.show()


def calculate_importance(
    input_csv: str,
    output_csv: Optional[str] = None,
    download_col: str = "downloads_window",
    down_weight: float = 0.8,
    up_weight: float = 0.2,
    metric_rank_weight: float = 0.5,
    download_rank_weight: float = 0.5,
    metric_tail_quantile: float = 0.99,
    download_tail_quantile: float = 0.99,
    new_col: str = "importance_value_with_download_portion",
    show_plots: bool = True,
    top_k: int = 20,
) -> pd.DataFrame:
    """
    Final importance:

        structural_importance =
            down_weight * S_down_component
            + up_weight * S_up_component

        importance_value =
            structural_importance * downloads_portion

    Where:
      - S_down_component keeps S_down=0 as 0 and processes positive S_down
      - S_up_component keeps S_up=0 as 0 and processes positive S_up
      - downloads_portion keeps downloads=0 as 0 and processes positive downloads
    """

    required_cols = {"S_down", "S_up", download_col}

    df = pd.read_csv(input_csv)

    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Input CSV missing required columns: {sorted(missing_cols)}. "
            f"Available columns: {list(df.columns)}"
        )

    if down_weight < 0 or up_weight < 0:
        raise ValueError("down_weight and up_weight must be non-negative.")

    weight_sum = down_weight + up_weight
    if weight_sum <= 0:
        raise ValueError("down_weight + up_weight must be positive.")

    down_weight = down_weight / weight_sum
    up_weight = up_weight / weight_sum

    for col in ["S_down", "S_up", download_col]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)

    print_distribution_summary(df, ["S_down", "S_up", download_col])

    zero_aware_tail_aware_score(
        df=df,
        source_col="S_down",
        prefix="S_down",
        rank_weight=metric_rank_weight,
        tail_quantile=metric_tail_quantile,
    )

    zero_aware_tail_aware_score(
        df=df,
        source_col="S_up",
        prefix="S_up",
        rank_weight=metric_rank_weight,
        tail_quantile=metric_tail_quantile,
    )

    zero_aware_tail_aware_score(
        df=df,
        source_col=download_col,
        prefix="downloads",
        rank_weight=download_rank_weight,
        tail_quantile=download_tail_quantile,
    )

    df["structural_importance_0p8_down_0p2_up"] = (
        float(down_weight) * df["S_down_component"]
        + float(up_weight) * df["S_up_component"]
    )

    df["downloads_portion"] = df["downloads_component"]

    df[new_col] = (
        df["structural_importance_0p8_down_0p2_up"]
        * df["downloads_portion"]
    )

    # Compatibility aliases for later scripts.
    df["importance"] = df[new_col]
    df["importance_value"] = df[new_col]
    df["importance_with_download_portion"] = df[new_col]

    df = df.sort_values(new_col, ascending=False).reset_index(drop=True)

    print("\nCalculation setting:")
    print(f"- input_csv: {input_csv}")
    print(f"- output_csv: {output_csv if output_csv else 'None, not saving'}")
    print(f"- rows: {len(df)}")
    print(f"- download_col: {download_col}")
    print(f"- structural weights: S_down={down_weight:.4f}, S_up={up_weight:.4f}")
    print(f"- metric positive blend: rank={metric_rank_weight:.4f}, log_tail={1 - metric_rank_weight:.4f}")
    print(f"- download positive blend: rank={download_rank_weight:.4f}, log_tail={1 - download_rank_weight:.4f}")
    print(f"- metric tail winsor quantile: {metric_tail_quantile}")
    print(f"- download tail winsor quantile: {download_tail_quantile}")
    print(f"- final column: {new_col}")

    display_cols = [
        "crate_id",
        "crate_name",
        "S_down",
        "S_up",
        download_col,
        "S_down_component",
        "S_up_component",
        "structural_importance_0p8_down_0p2_up",
        "downloads_portion",
        new_col,
    ]
    display_cols = [col for col in display_cols if col in df.columns]

    print(f"\nTop {top_k} crates by final importance:")
    print(df[display_cols].head(top_k).to_string(index=False))

    if output_csv:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"\nSaved result to: {output_path}")

    if show_plots:
        for col in ["S_down", "S_up", download_col]:
            plot_positive_log_distribution(df, col)

        plot_processed_vs_raw(df, "S_down", "S_down_component")
        plot_processed_vs_raw(df, "S_up", "S_up_component")
        plot_processed_vs_raw(df, download_col, "downloads_portion")
        plot_top_crates(df, new_col, top_k=top_k)

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compute zero-aware, heavy-tail-aware crate importance "
            "with downloads portion."
        )
    )

    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Input CSV path.",
    )

    parser.add_argument(
        "--output-csv",
        default=str(DEFAULT_OUTPUT),
        help=(
            "Optional output CSV path. "
            "Default is None, so the script does not save a result file."
        ),
    )

    parser.add_argument(
        "--download-col",
        default="downloads_window",
        help="Column name for crate download numbers. Default: downloads_window.",
    )

    parser.add_argument(
        "--down-weight",
        type=float,
        default=0.8,
        help="Weight for processed S_down. Default: 0.8.",
    )

    parser.add_argument(
        "--up-weight",
        type=float,
        default=0.2,
        help="Weight for processed S_up. Default: 0.2.",
    )

    parser.add_argument(
        "--metric-rank-weight",
        type=float,
        default=0.5,
        help=(
            "Blend weight for positive-only percentile rank of S_down/S_up. "
            "Remaining weight is assigned to log1p-winsorized min-max score. "
            "Default: 0.5."
        ),
    )

    parser.add_argument(
        "--download-rank-weight",
        type=float,
        default=0.5,
        help=(
            "Blend weight for positive-only percentile rank of downloads. "
            "Remaining weight is assigned to log1p-winsorized min-max score. "
            "Default: 0.5."
        ),
    )

    parser.add_argument(
        "--metric-tail-quantile",
        type=float,
        default=0.99,
        help="Winsorization upper quantile for log1p S_down/S_up. Default: 0.99.",
    )

    parser.add_argument(
        "--download-tail-quantile",
        type=float,
        default=0.99,
        help="Winsorization upper quantile for log1p downloads. Default: 0.99.",
    )

    parser.add_argument(
        "--new-col",
        default="importance_value_with_download_portion",
        help="Name of the final importance column.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Number of top crates to print and plot. Default: 20.",
    )

    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable visualization graphs.",
    )

    args = parser.parse_args()

    calculate_importance(
        input_csv=args.input,
        output_csv=args.output_csv,
        download_col=args.download_col,
        down_weight=args.down_weight,
        up_weight=args.up_weight,
        metric_rank_weight=args.metric_rank_weight,
        download_rank_weight=args.download_rank_weight,
        metric_tail_quantile=args.metric_tail_quantile,
        download_tail_quantile=args.download_tail_quantile,
        new_col=args.new_col,
        show_plots=not args.no_plot,
        top_k=args.top_k,
    )
