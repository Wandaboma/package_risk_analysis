"""
Build an editable monthly unique-advisory distribution table and plot.

Default workflow:
  1. If the editable table does not exist, build it from the updated Rust
     advisory JSONL.
  2. Plot from the editable table.

After manually changing the table, rerun this script without --rebuild-table to
update the graph using your edited experiment-setting numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
GRAPH_DIR = ROOT / "graph"

DEFAULT_ADVISORIES = DATA_DIR / "rust_advisories_stream_20260818.jsonl"
DEFAULT_TABLE = GRAPH_DIR / "monthly_advisory_package_distribution_table.csv"
OUT_PNG = GRAPH_DIR / "monthly_advisory_package_distribution.png"
OUT_EPS = GRAPH_DIR / "monthly_advisory_package_distribution.eps"
OUT_PDF = GRAPH_DIR / "monthly_advisory_package_distribution.pdf"

START_MONTH = "2024-08"
END_MONTH = "2026-07"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--advisories", default=str(DEFAULT_ADVISORIES))
    parser.add_argument("--table", default=str(DEFAULT_TABLE))
    parser.add_argument("--start-month", default=START_MONTH)
    parser.add_argument("--end-month", default=END_MONTH)
    parser.add_argument("--rebuild-table", action="store_true")
    return parser.parse_args()


def is_critical(row: pd.Series) -> bool:
    cvss = row.get("cvss_score")
    try:
        if pd.notna(cvss) and str(cvss).strip() not in {"", "0", "0.0", "null", "None"}:
            return float(cvss) >= 9.0
    except (TypeError, ValueError):
        pass
    return str(row.get("severity")).strip().upper() == "CRITICAL"


def load_advisories(path: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            package = item.get("package") or item.get("package_name") or item.get("crate_name")
            published = item.get("publishedAt") or item.get("published_at") or item.get("published")
            rows.append(
                {
                    "ghsa_id": item.get("ghsaId") or item.get("ghsa_id"),
                    "package": package,
                    "published_at": published,
                    "severity": item.get("severity"),
                    "cvss_score": item.get("cvss_score"),
                }
            )

    df = pd.DataFrame(rows)
    df["package"] = df["package"].astype(str).str.strip().str.lower()
    df["ghsa_id"] = df["ghsa_id"].astype(str).str.strip()
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    df = df.dropna(subset=["package", "published_at"]).copy()
    df = df[df["package"].ne("") & df["package"].ne("none")].copy()
    df = df[df["ghsa_id"].ne("") & df["ghsa_id"].ne("None") & df["ghsa_id"].ne("nan")].copy()
    df["month"] = df["published_at"].dt.strftime("%Y-%m")
    df["is_critical"] = df.apply(is_critical, axis=1)
    return df


def build_table(advisories: Path, start_month: str, end_month: str) -> pd.DataFrame:
    df = load_advisories(advisories)
    months = pd.period_range(start_month, end_month, freq="M").astype(str)
    scoped = df[df["month"].isin(months)].copy()

    rows: list[dict[str, object]] = []
    for month in months:
        part = scoped[scoped["month"] == month]
        critical = part[part["is_critical"]]
        advisory_count = int(part["ghsa_id"].nunique())
        critical_advisory_count = int(critical["ghsa_id"].nunique())
        rows.append(
            {
                "month": month,
                "advisory_rows": int(len(part)),
                "unique_advisories": advisory_count,
                "packages_with_advisories": int(part["package"].nunique()),
                "critical_unique_advisories": critical_advisory_count,
                "critical_proportion_percent": (
                    critical_advisory_count / advisory_count * 100 if advisory_count else 0.0
                ),
            }
        )
    return pd.DataFrame(rows)


def read_table(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path)
    required = {
        "month",
        "unique_advisories",
        "critical_unique_advisories",
        "critical_proportion_percent",
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Editable table missing columns: {sorted(missing)}")
    return table


def plot_table(table: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 18,
            "axes.labelsize": 21,
            "xtick.labelsize": 17,
            "ytick.labelsize": 17,
            "legend.fontsize": 16,
            "axes.linewidth": 1.2,
            "savefig.dpi": 600,
        }
    )

    months = table["month"].astype(str).str.replace("-", ".")
    advisories = table["unique_advisories"].astype(float)
    critical = table["critical_unique_advisories"].astype(float)
    proportions = table["critical_proportion_percent"].astype(float)
    x = np.arange(len(table))

    fig, ax_count = plt.subplots(figsize=(13.2, 6.6))
    ax_prop = ax_count.twinx()

    ax_count.bar(
        x,
        advisories,
        width=0.68,
        color="#c4ccd6",
        edgecolor="#3f4a56",
        linewidth=1.1,
        label="Unique advisories",
    )
    ax_count.bar(
        x,
        critical,
        width=0.68,
        color="#8b1e1e",
        edgecolor="#4f1010",
        linewidth=1.0,
        label="Critical advisories",
    )
    line = ax_prop.plot(
        x,
        proportions,
        color="#1f4e79",
        marker="o",
        markersize=7.5,
        linewidth=3.0,
        label="Critical proportion",
    )

    max_advisories = max(advisories.max(), 1)
    max_prop = max(proportions.max(), 1)
    for idx, row in table.iterrows():
        adv = int(row["unique_advisories"])
        crit = int(row["critical_unique_advisories"])
        pct = float(row["critical_proportion_percent"])
        ax_count.text(
            idx,
            adv + max_advisories * 0.018,
            str(adv),
            ha="center",
            va="bottom",
            fontsize=14,
            color="#2f3542",
        )
        if crit > 0:
            ax_count.text(
                idx,
                crit + max_advisories * 0.018,
                str(crit),
                ha="center",
                va="bottom",
                fontsize=14,
                color="#8b1e1e",
                fontweight="bold",
            )
        ax_prop.text(
            idx + 0.06,
            pct + max_prop * 0.035,
            f"{pct:.1f}%",
            ha="left",
            va="bottom",
            fontsize=13,
            color="#1f4e79",
        )

    ax_count.set_xticks(x)
    ax_count.set_xticklabels(months, rotation=30, ha="right")
    ax_count.set_ylabel("Unique advisories")
    ax_prop.set_ylabel("Critical advisory proportion (%)")
    ax_count.set_ylim(0, max_advisories * 1.18)
    ax_prop.set_ylim(0, max(10, max_prop * 1.28))
    ax_count.grid(axis="y", color="#d8dde3", linewidth=0.8, linestyle="--")
    ax_count.set_axisbelow(True)

    handles_count, labels_count = ax_count.get_legend_handles_labels()
    handles_prop, labels_prop = ax_prop.get_legend_handles_labels()
    ax_count.legend(handles_count + line, labels_count + labels_prop, loc="upper left", frameon=False)

    ax_count.spines["top"].set_visible(False)
    ax_prop.spines["top"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=600)
    fig.savefig(OUT_EPS, format="eps", dpi=600)
    fig.savefig(OUT_PDF)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    table_path = Path(args.table)
    if args.rebuild_table or not table_path.exists():
        table = build_table(Path(args.advisories), args.start_month, args.end_month)
        table.to_csv(table_path, index=False)
    else:
        table = read_table(table_path)

    plot_table(table)
    print(table.to_string(index=False))
    print(f"Wrote editable table: {table_path}")
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_EPS}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
