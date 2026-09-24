"""
Count and visualize the distribution of CRITICAL vulnerability cases.

The validation code treats future critical cases as crates whose maximum
future advisory severity is CRITICAL, using advisories published on or after
2025-10-01 by default. This script reports the distribution at several levels:
raw vulnerability rows, unique GHSA advisories, and unique affected crates.

Outputs:
  - result/critical_case_distribution_summary.csv
  - result/critical_case_distribution_monthly.csv
  - result/critical_case_distribution_quarterly.csv
  - graph/critical_case_distribution.png
  - graph/critical_case_distribution.eps
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "result"
GRAPH_DIR = ROOT / "graph"

VULN_CSV = DATA_DIR / "github_crate_vulnerabilities_20260320_152944.csv"
SUMMARY_CSV = RESULT_DIR / "critical_case_distribution_summary.csv"
MONTHLY_CSV = RESULT_DIR / "critical_case_distribution_monthly.csv"
QUARTERLY_CSV = RESULT_DIR / "critical_case_distribution_quarterly.csv"
OUT_PNG = GRAPH_DIR / "critical_case_distribution.png"
OUT_EPS = GRAPH_DIR / "critical_case_distribution.eps"

CUTOFF = pd.Timestamp("2025-10-01T00:00:00Z")
SEVERITY_ORDER = ["LOW", "MODERATE", "HIGH", "CRITICAL"]
SEVERITY_TO_NUMERIC = {"LOW": 1, "MODERATE": 2, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
NUMERIC_TO_SEVERITY = {1: "LOW", 2: "MODERATE", 3: "HIGH", 4: "CRITICAL"}


def normalize_severity(series: pd.Series) -> pd.Series:
    upper = series.astype(str).str.strip().str.upper()
    numeric = upper.map(SEVERITY_TO_NUMERIC)
    return numeric.map(NUMERIC_TO_SEVERITY)


def load_vulnerabilities() -> pd.DataFrame:
    df = pd.read_csv(VULN_CSV)
    required = {"ghsaId", "severity", "publishedAt", "package_name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()
    df["published_at"] = pd.to_datetime(df["publishedAt"], errors="coerce", utc=True)
    df["severity_norm"] = normalize_severity(df["severity"])
    df["severity_numeric"] = df["severity_norm"].map({"LOW": 1, "MODERATE": 2, "HIGH": 3, "CRITICAL": 4})
    df["package_norm"] = df["package_name"].astype(str).str.strip().str.lower()
    df = df.dropna(subset=["published_at", "severity_norm", "package_norm", "ghsaId"]).copy()
    df["month"] = df["published_at"].dt.to_period("M").astype(str)
    df["quarter"] = df["published_at"].dt.to_period("Q").astype(str)
    return df


def severity_counts(df: pd.DataFrame, level: str) -> pd.DataFrame:
    if level == "raw_rows":
        base = df
    elif level == "unique_advisories":
        base = (
            df.sort_values(["ghsaId", "severity_numeric", "published_at"], ascending=[True, False, True])
            .drop_duplicates("ghsaId")
            .copy()
        )
    elif level == "unique_crates_max_severity":
        base = (
            df.sort_values(["package_norm", "severity_numeric", "published_at"], ascending=[True, False, True])
            .drop_duplicates("package_norm")
            .copy()
        )
    else:
        raise ValueError(f"Unknown level: {level}")

    counts = base["severity_norm"].value_counts().reindex(SEVERITY_ORDER, fill_value=0)
    total = int(counts.sum())
    out = counts.reset_index()
    out.columns = ["severity", "count"]
    out["proportion"] = out["count"] / total if total else 0.0
    out["level"] = level
    out["total"] = total
    return out[["level", "severity", "count", "proportion", "total"]]


def period_distribution(df: pd.DataFrame, period_col: str) -> pd.DataFrame:
    raw = (
        df.groupby([period_col, "severity_norm"])
        .size()
        .unstack("severity_norm", fill_value=0)
        .reindex(columns=SEVERITY_ORDER, fill_value=0)
    )

    unique_adv = (
        df.sort_values(["ghsaId", "severity_numeric", "published_at"], ascending=[True, False, True])
        .drop_duplicates("ghsaId")
        .groupby([period_col, "severity_norm"])
        .size()
        .unstack("severity_norm", fill_value=0)
        .reindex(columns=SEVERITY_ORDER, fill_value=0)
    )

    unique_pkg_period = (
        df.sort_values(["package_norm", period_col, "severity_numeric"], ascending=[True, True, False])
        .drop_duplicates(["package_norm", period_col])
        .groupby([period_col, "severity_norm"])
        .size()
        .unstack("severity_norm", fill_value=0)
        .reindex(columns=SEVERITY_ORDER, fill_value=0)
    )

    periods = sorted(set(raw.index) | set(unique_adv.index) | set(unique_pkg_period.index))
    rows: list[dict[str, object]] = []
    for period in periods:
        row: dict[str, object] = {period_col: period}
        for severity in SEVERITY_ORDER:
            row[f"raw_rows_{severity.lower()}"] = int(raw.reindex(periods, fill_value=0).loc[period, severity])
            row[f"unique_advisories_{severity.lower()}"] = int(
                unique_adv.reindex(periods, fill_value=0).loc[period, severity]
            )
            row[f"unique_crates_{severity.lower()}"] = int(
                unique_pkg_period.reindex(periods, fill_value=0).loc[period, severity]
            )
        row["raw_rows_total"] = sum(row[f"raw_rows_{severity.lower()}"] for severity in SEVERITY_ORDER)
        row["unique_advisories_total"] = sum(
            row[f"unique_advisories_{severity.lower()}"] for severity in SEVERITY_ORDER
        )
        row["unique_crates_total"] = sum(row[f"unique_crates_{severity.lower()}"] for severity in SEVERITY_ORDER)
        row["critical_unique_crate_share"] = (
            row["unique_crates_critical"] / row["unique_crates_total"] if row["unique_crates_total"] else 0.0
        )
        rows.append(row)

    return pd.DataFrame(rows)


def future_label_summary(df: pd.DataFrame) -> pd.DataFrame:
    future = df[df["published_at"].ge(CUTOFF)].copy()
    pkg_max = (
        future.groupby("package_norm")
        .agg(
            future_vuln_rows=("package_norm", "size"),
            unique_future_advisories=("ghsaId", "nunique"),
            max_severity_numeric=("severity_numeric", "max"),
            first_future_advisory=("published_at", "min"),
        )
        .reset_index()
    )
    pkg_max["max_severity"] = pkg_max["max_severity_numeric"].map(NUMERIC_TO_SEVERITY)
    pkg_max["has_future_high_or_critical"] = (pkg_max["max_severity_numeric"] >= 3).astype(int)
    pkg_max["has_future_critical"] = (pkg_max["max_severity_numeric"] >= 4).astype(int)

    total_future_crates = len(pkg_max)
    high_critical = int(pkg_max["has_future_high_or_critical"].sum())
    critical = int(pkg_max["has_future_critical"].sum())

    return pd.DataFrame(
        [
            {
                "level": "future_label_unique_crates_after_cutoff",
                "severity": "HIGH_OR_CRITICAL",
                "count": high_critical,
                "proportion": high_critical / total_future_crates if total_future_crates else 0.0,
                "total": total_future_crates,
            },
            {
                "level": "future_label_unique_crates_after_cutoff",
                "severity": "CRITICAL",
                "count": critical,
                "proportion": critical / total_future_crates if total_future_crates else 0.0,
                "total": total_future_crates,
            },
        ]
    )


def build_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    df = load_vulnerabilities()
    future = df[df["published_at"].ge(CUTOFF)].copy()

    summary_parts = []
    for scope, scoped_df in [("all_advisories", df), ("future_after_cutoff", future)]:
        for level in ["raw_rows", "unique_advisories", "unique_crates_max_severity"]:
            counts = severity_counts(scoped_df, level)
            counts["scope"] = scope
            summary_parts.append(counts)
    summary_parts.append(future_label_summary(df).assign(scope="future_after_cutoff"))

    summary_df = pd.concat(summary_parts, ignore_index=True)
    summary_df = summary_df[["scope", "level", "severity", "count", "proportion", "total"]]
    monthly_df = period_distribution(df, "month")
    quarterly_df = period_distribution(df, "quarter")

    summary_df.to_csv(SUMMARY_CSV, index=False)
    monthly_df.to_csv(MONTHLY_CSV, index=False)
    quarterly_df.to_csv(QUARTERLY_CSV, index=False)
    return summary_df, monthly_df, quarterly_df


def plot_distribution(monthly_df: pd.DataFrame, quarterly_df: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.linewidth": 1.0,
            "savefig.dpi": 600,
        }
    )

    fig, (ax_month, ax_quarter) = plt.subplots(2, 1, figsize=(10.5, 7.2), constrained_layout=True)

    months = monthly_df["month"].tolist()
    x = np.arange(len(months))
    bottom = np.zeros(len(months))
    colors = {"LOW": "#9ecae1", "MODERATE": "#6baed6", "HIGH": "#2171b5", "CRITICAL": "#8b0000"}
    for severity in SEVERITY_ORDER:
        values = monthly_df[f"unique_advisories_{severity.lower()}"].to_numpy()
        ax_month.bar(x, values, bottom=bottom, color=colors[severity], edgecolor="white", linewidth=0.5, label=severity)
        bottom += values

    ax_month.axvline(months.index("2025-10") - 0.5 if "2025-10" in months else len(months), color="#333333", linewidth=1.2, linestyle="--")
    ax_month.set_ylabel("Unique GHSA advisories")
    ax_month.set_xticks(x)
    ax_month.set_xticklabels(months, rotation=45, ha="right")
    ax_month.legend(ncol=4, frameon=False, loc="upper left")
    ax_month.grid(axis="y", color="#d9d9d9", linewidth=0.7)

    quarters = quarterly_df["quarter"].tolist()
    xq = np.arange(len(quarters))
    ax_quarter.bar(
        xq - 0.18,
        quarterly_df["unique_crates_high"].to_numpy(),
        width=0.36,
        color="#2171b5",
        label="HIGH crates",
    )
    ax_quarter.bar(
        xq + 0.18,
        quarterly_df["unique_crates_critical"].to_numpy(),
        width=0.36,
        color="#8b0000",
        label="CRITICAL crates",
    )
    ax_quarter.set_ylabel("Unique affected crates")
    ax_quarter.set_xticks(xq)
    ax_quarter.set_xticklabels(quarters, rotation=30, ha="right")
    ax_quarter.legend(frameon=False)
    ax_quarter.grid(axis="y", color="#d9d9d9", linewidth=0.7)

    fig.savefig(OUT_PNG, dpi=600)
    fig.savefig(OUT_EPS, format="eps", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    summary, monthly, quarterly = build_tables()
    plot_distribution(monthly, quarterly)

    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {MONTHLY_CSV}")
    print(f"Wrote {QUARTERLY_CSV}")
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_EPS}")
    print("\nCritical counts")
    critical = summary[summary["severity"].isin(["CRITICAL", "HIGH_OR_CRITICAL"])]
    print(critical.to_string(index=False))
    print("\nMonthly critical distribution")
    monthly_keep = monthly[["month", "unique_advisories_critical", "unique_crates_critical", "unique_crates_total", "critical_unique_crate_share"]]
    print(monthly_keep.to_string(index=False))
