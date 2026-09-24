"""
Visualize monthly Rust advisory volume and critical-case proportion.

Critical cases are counted at package-month level: if a package has multiple
critical advisories in the same month, it contributes one critical case.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "result"
GRAPH_DIR = ROOT / "graph"

ADVISORY_PATH = DATA_DIR / "rust_advisories_stream_20260818.jsonl"
OUT_CSV = RESULT_DIR / "monthly_advisory_critical_proportion.csv"
OUT_PNG = GRAPH_DIR / "monthly_advisory_critical_proportion.png"
OUT_EPS = GRAPH_DIR / "monthly_advisory_critical_proportion.eps"
OUT_PDF = GRAPH_DIR / "monthly_advisory_critical_proportion.pdf"

START_MONTH = "2025-11"
END_MONTH = "2026-03"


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
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    df = df.dropna(subset=["package", "published_at"]).copy()
    df = df[df["package"].ne("") & df["package"].ne("none")].copy()
    df["month"] = df["published_at"].dt.strftime("%Y-%m")
    df["is_critical"] = df.apply(is_critical, axis=1)
    return df


def is_critical(row: pd.Series) -> bool:
    cvss = row.get("cvss_score")
    try:
        if pd.notna(cvss) and str(cvss).strip() not in {"", "0", "0.0", "null", "None"}:
            return float(cvss) >= 9.0
    except (TypeError, ValueError):
        pass
    return str(row.get("severity")).strip().upper() == "CRITICAL"


def build_monthly_table(df: pd.DataFrame) -> pd.DataFrame:
    months = pd.period_range(START_MONTH, END_MONTH, freq="M").astype(str)
    scoped = df[df["month"].isin(months)].copy()

    rows: list[dict[str, object]] = []
    for month in months:
        part = scoped[scoped["month"] == month]
        critical_part = part[part["is_critical"]]
        total_packages = int(part["package"].nunique())
        critical_packages = int(critical_part["package"].nunique())
        rows.append(
            {
                "month": month,
                "raw_advisory_rows": int(len(part)),
                "unique_advisories": int(part["ghsa_id"].nunique()),
                "unique_advisory_packages": total_packages,
                "critical_unique_packages": critical_packages,
                "critical_package_proportion": critical_packages / total_packages if total_packages else 0.0,
            }
        )

    return pd.DataFrame(rows)


def plot_monthly(monthly: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 18,
            "axes.labelsize": 20,
            "xtick.labelsize": 17,
            "ytick.labelsize": 17,
            "legend.fontsize": 16,
            "axes.linewidth": 1.2,
            "savefig.dpi": 600,
        }
    )

    x = np.arange(len(monthly))
    fig, ax_count = plt.subplots(figsize=(10.8, 6.2))
    ax_prop = ax_count.twinx()

    bars = ax_count.bar(
        x,
        monthly["unique_advisory_packages"],
        width=0.62,
        color="#b9c3cf",
        edgecolor="#4a5563",
        linewidth=1.2,
        label="Packages with advisories",
    )
    ax_count.bar(
        x,
        monthly["critical_unique_packages"],
        width=0.62,
        color="#8b1e1e",
        edgecolor="#4f1010",
        linewidth=1.0,
        label="Critical packages",
    )

    line = ax_prop.plot(
        x,
        monthly["critical_package_proportion"] * 100,
        color="#1f4e79",
        marker="o",
        markersize=8,
        linewidth=3.0,
        label="Critical proportion",
    )

    for idx, row in monthly.iterrows():
        total = int(row["unique_advisory_packages"])
        crit = int(row["critical_unique_packages"])
        pct = row["critical_package_proportion"] * 100
        ax_count.text(
            idx,
            total + max(monthly["unique_advisory_packages"]) * 0.018,
            str(total),
            ha="center",
            va="bottom",
            fontsize=15,
            color="#2f3542",
        )
        ax_count.text(
            idx,
            max(crit + max(monthly["unique_advisory_packages"]) * 0.018, 3),
            str(crit),
            ha="center",
            va="bottom",
            fontsize=15,
            color="#8b1e1e",
            fontweight="bold",
        )
        ax_prop.text(
            idx + 0.07,
            pct + 1.2,
            f"{pct:.1f}%",
            ha="left",
            va="bottom",
            fontsize=14,
            color="#1f4e79",
        )

    ax_count.set_xticks(x)
    ax_count.set_xticklabels(monthly["month"].str.replace("-", "."))
    ax_count.set_ylabel("Unique packages")
    ax_prop.set_ylabel("Critical package proportion (%)")
    ax_count.set_ylim(0, monthly["unique_advisory_packages"].max() * 1.18)
    ax_prop.set_ylim(0, max(35, (monthly["critical_package_proportion"] * 100).max() * 1.25))
    ax_count.grid(axis="y", color="#d9d9d9", linewidth=0.8, linestyle="--")
    ax_count.set_axisbelow(True)

    handles_count, labels_count = ax_count.get_legend_handles_labels()
    handles_prop, labels_prop = ax_prop.get_legend_handles_labels()
    ax_count.legend(
        handles_count + line,
        labels_count + labels_prop,
        loc="upper left",
        frameon=False,
        ncol=1,
    )

    for spine in ["top"]:
        ax_count.spines[spine].set_visible(False)
        ax_prop.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=600)
    fig.savefig(OUT_EPS, format="eps", dpi=600)
    fig.savefig(OUT_PDF)
    plt.close(fig)


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    df = load_advisories(ADVISORY_PATH)
    monthly = build_monthly_table(df)
    monthly.to_csv(OUT_CSV, index=False)
    plot_monthly(monthly)

    total_critical = int(monthly["critical_unique_packages"].sum())
    print(monthly.to_string(index=False))
    print(f"Total package-month critical cases from {START_MONTH} to {END_MONTH}: {total_critical}")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_EPS}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
