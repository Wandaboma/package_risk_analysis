#!/usr/bin/env python3
"""Compare the proposed crate importance with OpenSSF Criticality Score.

OpenSSF Criticality Score's default_score is a weighted arithmetic mean of
log-normalized repository activity and influence signals. Both metrics range
from 0 to 1 and point in the same direction: higher means more important.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMPORTANCE = ROOT / "result" / "all_crates_importance_processed.csv"
DEFAULT_CRATES = ROOT / "data" / "crates.csv"
DEFAULT_OUTPUT = ROOT / "result" / "openssf_criticality_comparison"
DEFAULT_METRIC = "importance_with_download_portion"
DEFAULT_CRITICALITY_SOURCE = (
    "https://storage.googleapis.com/ossf-criticality-score/"
    "2025.07.25/010355/all.csv"
)
CRITICALITY_COLUMNS = [
    "repo.url",
    "repo.language",
    "legacy.created_since",
    "legacy.updated_since",
    "legacy.contributor_count",
    "legacy.org_count",
    "legacy.commit_frequency",
    "legacy.recent_release_count",
    "legacy.updated_issues_count",
    "legacy.closed_issues_count",
    "legacy.issue_comment_frequency",
    "legacy.github_mention_count",
    "depsdev.dependent_count",
    "default_score",
    "collection_date",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare crate importance with OpenSSF Criticality Score."
    )
    parser.add_argument("--importance", default=str(DEFAULT_IMPORTANCE))
    parser.add_argument("--crates", default=str(DEFAULT_CRATES))
    parser.add_argument("--metric-col", default=DEFAULT_METRIC)
    parser.add_argument(
        "--criticality-csv",
        default=DEFAULT_CRITICALITY_SOURCE,
        help="OpenSSF Criticality Score all.csv path or URL.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--repo-aggregation",
        choices=["max", "mean", "sum"],
        default="max",
        help="Aggregate proposed scores when several crates share a repository.",
    )
    return parser.parse_args()


def github_project(value: Any) -> str | None:
    """Normalize a GitHub URL or project key to github.com/owner/repository."""
    if pd.isna(value):
        return None
    raw = str(value).strip()
    if not raw:
        return None
    raw = raw.replace("git@github.com:", "https://github.com/", 1)
    raw = raw.replace("ssh://git@github.com/", "https://github.com/", 1)
    if raw.lower().startswith("github.com/"):
        raw = "https://" + raw

    parsed = urlparse(raw)
    if (parsed.hostname or "").lower() not in {"github.com", "www.github.com"}:
        return None
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        return None
    owner, repository = parts[:2]
    if repository.lower().endswith(".git"):
        repository = repository[:-4]
    if not owner or not repository:
        return None
    return f"github.com/{owner.lower()}/{repository.lower()}"


def load_crate_metrics(
    importance_path: str, crates_path: str, metric_col: str
) -> pd.DataFrame:
    importance = pd.read_csv(importance_path)
    required = {"crate_id", "crate_name", metric_col}
    missing = required - set(importance.columns)
    if missing:
        raise ValueError(f"Importance CSV missing columns: {sorted(missing)}")

    metadata = pd.read_csv(crates_path, usecols=["id", "repository"]).rename(
        columns={"id": "crate_id", "repository": "repository_url"}
    )
    importance = importance[["crate_id", "crate_name", metric_col]].copy()
    importance["crate_id"] = pd.to_numeric(importance["crate_id"], errors="coerce")
    importance[metric_col] = pd.to_numeric(importance[metric_col], errors="coerce")
    importance = importance.dropna(subset=["crate_id", metric_col])
    importance["crate_id"] = importance["crate_id"].astype(int)

    crates = importance.merge(metadata, on="crate_id", how="left", validate="many_to_one")
    crates["project"] = crates["repository_url"].map(github_project)
    return crates.dropna(subset=["project"]).copy()


def load_criticality_scores(source: str) -> pd.DataFrame:
    print(f"Loading OpenSSF Criticality Score data from {source} ...")
    criticality = pd.read_csv(source, usecols=CRITICALITY_COLUMNS, low_memory=False)
    criticality["project"] = criticality["repo.url"].map(github_project)
    criticality["openssf_criticality_score"] = pd.to_numeric(
        criticality["default_score"], errors="coerce"
    )
    criticality = criticality.dropna(
        subset=["project", "openssf_criticality_score"]
    ).copy()
    criticality = criticality.sort_values("collection_date").drop_duplicates(
        "project", keep="last"
    )
    return criticality.drop(columns=["default_score"])


def aggregate_repositories(
    crates: pd.DataFrame, metric_col: str, aggregation: str
) -> pd.DataFrame:
    repositories = crates.groupby("project", as_index=False).agg(
        proposed_metric=(metric_col, aggregation),
        crate_count=("crate_id", "size"),
        representative_crates=(
            "crate_name",
            lambda values: ";".join(sorted({str(value) for value in values})[:10]),
        ),
    )
    return repositories.sort_values("proposed_metric", ascending=False).reset_index(drop=True)


def add_comparison_columns(data: pd.DataFrame, metric_col: str) -> pd.DataFrame:
    compared = data.copy()
    compared["proposed_metric_rank_pct"] = compared[metric_col].rank(
        method="average", ascending=True, pct=True
    )
    compared["openssf_criticality_rank_pct"] = compared[
        "openssf_criticality_score"
    ].rank(method="average", ascending=True, pct=True)
    compared["rank_gap"] = (
        compared["proposed_metric_rank_pct"]
        - compared["openssf_criticality_rank_pct"]
    )
    compared["absolute_rank_gap"] = compared["rank_gap"].abs()
    return compared


def correlation_row(data: pd.DataFrame, level: str, metric_col: str) -> dict[str, Any]:
    clean = data[[metric_col, "openssf_criticality_score"]].dropna()
    result: dict[str, Any] = {"level": level, "n": len(clean)}
    if (
        len(clean) < 3
        or clean[metric_col].nunique() < 2
        or clean["openssf_criticality_score"].nunique() < 2
    ):
        result.update(
            pearson_r=np.nan,
            pearson_p=np.nan,
            spearman_rho=np.nan,
            spearman_p=np.nan,
        )
        return result

    pearson = pearsonr(clean[metric_col], clean["openssf_criticality_score"])
    spearman = spearmanr(clean[metric_col], clean["openssf_criticality_score"])
    result.update(
        pearson_r=float(pearson.statistic),
        pearson_p=float(pearson.pvalue),
        spearman_rho=float(spearman.statistic),
        spearman_p=float(spearman.pvalue),
    )
    return result


def save_rank_correlation_plot(repositories: pd.DataFrame, output_stem: Path) -> None:
    correlation = spearmanr(
        repositories["proposed_metric"],
        repositories["openssf_criticality_score"],
    )

    figure, axis = plt.subplots(figsize=(8.5, 7.5))
    density = axis.hexbin(
        repositories["proposed_metric_rank_pct"],
        repositories["openssf_criticality_rank_pct"],
        gridsize=45,
        mincnt=1,
        cmap="YlGnBu",
    )
    axis.plot(
        [0, 1],
        [0, 1],
        "--",
        linewidth=2,
        color="#555555",
        label="Perfect rank agreement",
    )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Proposed metric percentile", fontsize=20, labelpad=10)
    axis.set_ylabel("OpenSSF criticality percentile", fontsize=20, labelpad=10)
    axis.set_title(
        "Rank correlation with OpenSSF Criticality Score",
        fontsize=22,
        pad=16,
    )
    axis.tick_params(axis="both", labelsize=17, width=1.5, length=6)
    axis.text(
        0.03,
        0.97,
        f"Spearman $\\rho$ = {correlation.statistic:.3f}\n$n$ = {len(repositories):,}",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=17,
        linespacing=1.3,
        bbox={"facecolor": "white", "edgecolor": "#777777", "alpha": 0.9},
    )
    axis.legend(loc="lower right", frameon=True, fontsize=15)
    colorbar = figure.colorbar(density, ax=axis, pad=0.02)
    colorbar.set_label("Repository count", fontsize=18, labelpad=10)
    colorbar.ax.tick_params(labelsize=15, width=1.5, length=5)
    figure.tight_layout()
    for extension in ("png", "eps", "pdf"):
        figure.savefig(output_stem.with_suffix(f".{extension}"), dpi=300)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    crates = load_crate_metrics(args.importance, args.crates, args.metric_col)
    repositories = aggregate_repositories(crates, args.metric_col, args.repo_aggregation)
    criticality = load_criticality_scores(args.criticality_csv)

    matched_repositories = repositories.merge(criticality, on="project", how="inner")
    matched_repositories = add_comparison_columns(
        matched_repositories, "proposed_metric"
    )
    matched_crates = crates.merge(criticality, on="project", how="inner")
    matched_crates = add_comparison_columns(matched_crates, args.metric_col)

    correlations = pd.DataFrame(
        [
            correlation_row(matched_repositories, "repository", "proposed_metric"),
            correlation_row(matched_crates, "crate", args.metric_col),
        ]
    )
    matched_repositories.sort_values("proposed_metric", ascending=False).to_csv(
        output_dir / "matched_repositories.csv", index=False
    )
    matched_crates.sort_values(args.metric_col, ascending=False).to_csv(
        output_dir / "matched_crates.csv", index=False
    )
    matched_repositories.nlargest(100, "absolute_rank_gap").to_csv(
        output_dir / "largest_rank_gaps.csv", index=False
    )
    correlations.to_csv(output_dir / "correlations.csv", index=False)
    if not matched_repositories.empty:
        save_rank_correlation_plot(
            matched_repositories,
            output_dir / "openssf_criticality_rank_correlation",
        )

    summary = {
        "proposed_metric_column": args.metric_col,
        "openssf_metric_column": "default_score",
        "score_directions": "higher means more important for both metrics",
        "criticality_source": args.criticality_csv,
        "repository_aggregation": args.repo_aggregation,
        "mapped_crates": int(len(crates)),
        "mapped_github_repositories": int(len(repositories)),
        "openssf_criticality_repositories": int(len(criticality)),
        "matched_crates": int(len(matched_crates)),
        "matched_repositories": int(len(matched_repositories)),
        "repository_coverage_pct": float(100 * len(matched_repositories) / len(repositories)),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\n=== OpenSSF Criticality Score comparison ===")
    print(json.dumps(summary, indent=2))
    print("\n=== Correlations ===")
    print(correlations.to_string(index=False))
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()