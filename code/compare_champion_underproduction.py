#!/usr/bin/env python3
"""Compare the project hazard score with Champion-style underproduction.

This is a lightweight operationalization, not a reproduction of Champion and
Hill.  It uses existing crate downloads as importance and the existing
maintenance model's activity probability as quality:

    U_j = log(rank(downloads_j) / rank(activity_probability_j))

Ranks are ascending average ranks, so a popular but low-activity crate has a
large positive score.  The script reports only rank correlation and top-decile
set agreement for the three existing project measures.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT_DIR / "result"

DEFAULT_IMPORTANCE = RESULT_DIR / "all_crates_importance_processed.csv"
DEFAULT_COMBINED = RESULT_DIR / "crate_combined_criticality.csv"
DEFAULT_OUTPUT_DIR = RESULT_DIR / "champion_underproduction_comparison"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the lightweight Champion-style underproduction comparison."
    )
    parser.add_argument("--importance", default=str(DEFAULT_IMPORTANCE))
    parser.add_argument("--combined", default=str(DEFAULT_COMBINED))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args()


def normalize_crate_name(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.lower()


def load_unique_csv(
    path: str | Path, columns: list[str], source_name: str
) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=columns)
    frame = frame.dropna(subset=["crate_name"]).copy()
    frame["crate_name"] = normalize_crate_name(frame["crate_name"])
    frame = frame[frame["crate_name"].ne("")].copy()

    duplicates = int(frame["crate_name"].duplicated().sum())
    if duplicates:
        raise ValueError(
            f"{source_name} has {duplicates:,} duplicate normalized crate names."
        )
    return frame


def load_analysis_frame(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, int]]:
    downloads = load_unique_csv(
        args.importance,
        ["crate_name", "downloads_window"],
        "Importance input",
    )
    measures = load_unique_csv(
        args.combined,
        [
            "crate_name",
            "activity_probability",
            "importance_with_download_portion",
            "combined_score",
        ],
        "Combined-score input",
    )

    counts = {
        "downloads_input": len(downloads),
        "combined_input": len(measures),
    }
    frame = measures.merge(downloads, on="crate_name", how="inner")
    counts["joined_before_validation"] = len(frame)

    numeric_columns = [
        "downloads_window",
        "activity_probability",
        "importance_with_download_portion",
        "combined_score",
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(
        subset=numeric_columns
    )
    frame = frame[
        (frame["downloads_window"] >= 0)
        & frame["activity_probability"].between(0, 1)
    ].copy()
    counts["analysis_complete"] = len(frame)

    if frame.empty:
        raise ValueError("No crates have complete valid values for the comparison.")
    return frame.reset_index(drop=True), counts


def compute_underproduction(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["rank_downloads"] = rankdata(
        result["downloads_window"].to_numpy(dtype=float), method="average"
    )
    result["rank_maintenance_quality"] = rankdata(
        result["activity_probability"].to_numpy(dtype=float), method="average"
    )
    result["champion_underproduction_score"] = np.log(
        result["rank_downloads"] / result["rank_maintenance_quality"]
    )
    result["maintenance_risk"] = 1.0 - result["activity_probability"]
    return result


def fixed_top_set(frame: pd.DataFrame, column: str, size: int) -> set[str]:
    ordered = frame.sort_values(
        [column, "crate_name"], ascending=[False, True], kind="mergesort"
    )
    return set(ordered.head(size)["crate_name"])


def compare_rankings(frame: pd.DataFrame) -> pd.DataFrame:
    underproduction_column = "champion_underproduction_score"
    comparisons = [
        ("Overall Hazard", "combined_score"),
        ("Maintenance", "maintenance_risk"),
        ("Criticality", "importance_with_download_portion"),
    ]
    top_size = math.ceil(0.10 * len(frame))
    underproduction_top = fixed_top_set(frame, underproduction_column, top_size)
    rows = []

    for label, column in comparisons:
        rho, p_value = spearmanr(frame[underproduction_column], frame[column])
        comparison_top = fixed_top_set(frame, column, top_size)
        overlap_count = len(underproduction_top & comparison_top)
        union_count = len(underproduction_top | comparison_top)
        rows.append(
            {
                "comparison": f"Champion-style Underproduction vs. {label}",
                "comparison_column": column,
                "n": len(frame),
                "spearman_rho": float(rho),
                "spearman_p_value": float(p_value),
                "top_decile_size": top_size,
                "top_decile_overlap_count": overlap_count,
                "top_decile_overlap_percent": 100.0 * overlap_count / top_size,
                "top_decile_jaccard": overlap_count / union_count,
            }
        )
    return pd.DataFrame(rows)


def format_p_value(value: float) -> str:
    return "< 1e-300" if value == 0 else f"{value:.3e}"


def write_latex_table(comparisons: pd.DataFrame, path: Path) -> None:
    rows = []
    for row in comparisons.itertuples(index=False):
        label = row.comparison.replace("Champion-style Underproduction vs. ", "")
        rows.append(
            f"Champion-style Underproduction vs. {label} & "
            f"{row.spearman_rho:.3f} & {row.top_decile_overlap_percent:.1f}\\% \\\\"
        )

    content = "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\small",
            "\\begin{tabular}{lcc}",
            "\\hline",
            "\\textbf{Comparison} & \\textbf{Spearman $\\rho$} & \\textbf{Top-10\\% Overlap} \\\\",
            "\\hline",
            *rows,
            "\\hline",
            "\\end{tabular}",
            "\\caption{Comparison with a lightweight operationalization of Champion and Hill's underproduction framework.}",
            "\\label{tab:champion-underproduction}",
            "\\end{table}",
            "",
        ]
    )
    path.write_text(content, encoding="utf-8")


def write_report(
    comparisons: pd.DataFrame, counts: dict[str, int], path: Path
) -> None:
    n = int(comparisons.iloc[0]["n"])
    top_size = int(comparisons.iloc[0]["top_decile_size"])
    result_rows = []
    for row in comparisons.itertuples(index=False):
        result_rows.append(
            f"| {row.comparison} | {row.spearman_rho:.3f} | "
            f"{format_p_value(row.spearman_p_value)} | "
            f"{row.top_decile_overlap_count:,}/{row.top_decile_size:,} "
            f"({row.top_decile_overlap_percent:.1f}%) | {row.top_decile_jaccard:.3f} |"
        )

    report = f"""# Champion-style underproduction comparison

This experiment is **a lightweight operationalization of Champion and Hill's
underproduction framework**, not a reproduction of their implementation.

## Operationalization

For each crate $j$:

$$
U_j = \\log\\left(\\frac{{\\operatorname{{rank}}(downloads_j)}}
{{\\operatorname{{rank}}(maintenance\\ quality_j)}}\\right).
$$

`downloads_window` is the importance measure and the existing maintenance
model's `activity_probability` is the quality measure. Both use ascending
average ranks: larger downloads and better maintenance receive larger ranks.
Consequently, high demand combined with low predicted activity produces a high
$U_j$. No new data were collected.

## Cohort

- Downloads input: {counts['downloads_input']:,} unique crates
- Existing complete hazard-score input: {counts['combined_input']:,} unique crates
- Inner join before numeric validation: {counts['joined_before_validation']:,}
- Complete analysis cohort: **{counts['analysis_complete']:,}**
- Fixed top decile: $k=\\lceil0.10N\\rceil={top_size:,}$ crates

Ties use average ranks when constructing $U_j$. Top-decile sets use exactly
$k$ records, with crate name as a deterministic tie-breaker. “Overlap” is the
intersection divided by $k$; Jaccard is the intersection divided by the union.

## Results

| Comparison | Spearman rho | p-value | Top-10% overlap | Jaccard |
|---|---:|---:|---:|---:|
{chr(10).join(result_rows)}

The comparison is intentionally limited to the two requested statistics:
Spearman rank correlation and top-decile set agreement. Overall Hazard is the
existing three-dimensional score; Maintenance is oriented as risk
($1-activity\\ probability$); Criticality is the existing dependency-aware
importance measure.
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame, counts = load_analysis_frame(args)
    frame = compute_underproduction(frame)
    comparisons = compare_rankings(frame)

    score_columns = [
        "crate_name",
        "downloads_window",
        "activity_probability",
        "rank_downloads",
        "rank_maintenance_quality",
        "champion_underproduction_score",
        "maintenance_risk",
        "importance_with_download_portion",
        "combined_score",
    ]
    frame.sort_values(
        ["champion_underproduction_score", "crate_name"],
        ascending=[False, True],
        kind="mergesort",
    )[score_columns].to_csv(
        output_dir / "champion_underproduction_scores.csv", index=False
    )
    comparisons.to_csv(output_dir / "champion_underproduction_comparisons.csv", index=False)
    write_latex_table(comparisons, output_dir / "champion_underproduction_table.tex")
    write_report(comparisons, counts, output_dir / "report.md")

    print(f"Analysis cohort: {len(frame):,} crates")
    print(comparisons.to_string(index=False))
    print(f"Outputs: {output_dir}")


if __name__ == "__main__":
    main()