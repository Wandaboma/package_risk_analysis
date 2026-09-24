"""
Run combined-metric validation over multiple advisory time windows.

This script follows the experiment in validate_combined_metric_correlation.py:
  - load Rust advisories
  - map affected package to crate id
  - compute R1/R2/R3 normalized ranks
  - combined_metric = importance_norm + update_age_norm + replacement_norm
  - keep the highest-severity advisory per crate in each validation window
  - report Pearson/Spearman correlations against advisory severity

The extension here is an explicit advisory window [split_time, end_time].
For R2, the split time is used as the reference date, which avoids validating a
2026 split with a fixed November 2025 maintenance reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from math import erfc, sqrt


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "result"

DEFAULT_ADVISORIES = DATA_DIR / "rust_advisories_stream_20260818.jsonl"
if not DEFAULT_ADVISORIES.exists():
    DEFAULT_ADVISORIES = DATA_DIR / "rust_advisories_stream.jsonl"

WINDOWS = [
    ("2025_11_to_2026_03_31", "2025-11-01", "2026-03-31"),
    ("2025_12_to_2026_04_30", "2025-12-01", "2026-04-30"),
    ("2026_01_to_2026_05_31", "2026-01-01", "2026-05-31"),
    ("2026_02_to_2026_06_30", "2026-02-01", "2026-06-30"),
    ("2026_03_to_2026_07_31", "2026-03-01", "2026-07-31"),
]

SEVERITY_MAPPING = {
    "LOW": 2.0,
    "MODERATE": 5.5,
    "MEDIUM": 5.5,
    "HIGH": 8.0,
    "CRITICAL": 9.5,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--advisories", default=str(DEFAULT_ADVISORIES))
    parser.add_argument("--crates", default=str(DATA_DIR / "crates.csv"))
    parser.add_argument("--versions", default=str(DATA_DIR / "versions.csv"))
    parser.add_argument("--importance", default=str(RESULT_DIR / "all_crates_importance_processed.csv"))
    parser.add_argument("--replacement", default=str(RESULT_DIR / "crate_replacement_metric.csv"))
    parser.add_argument("--output-dir", default=str(RESULT_DIR / "combined_metric_time_window_validation"))
    parser.add_argument("--top-misfit", type=int, default=50, help="Number of top misfit crates to exclude when computing filtered correlations")
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    return parser.parse_args()


def load_advisories(path: str | Path) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            pkg = obj.get("package") or obj.get("package_name") or obj.get("crate_name")
            published = obj.get("publishedAt") or obj.get("published_at") or obj.get("published")
            rows.append(
                {
                    "package": pkg,
                    "published_at": published,
                    "cvss_score": obj.get("cvss_score"),
                    "severity": obj.get("severity"),
                    "ghsaId": obj.get("ghsaId"),
                }
            )
    df = pd.DataFrame(rows).dropna(subset=["package"])
    df["package"] = df["package"].astype(str).str.strip().str.lower()
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    df = df.dropna(subset=["published_at"]).copy()
    return df


def map_severity(row: pd.Series) -> float:
    cvss = row.get("cvss_score")
    if pd.notna(cvss) and cvss not in (None, "", "null"):
        try:
            value = float(cvss)
            if value != 0.0:
                return value
        except (TypeError, ValueError):
            pass
    label = row.get("severity")
    if pd.isna(label):
        return np.nan
    return SEVERITY_MAPPING.get(str(label).upper(), np.nan)


def severity_bucket(score: float) -> str:
    if pd.isna(score):
        return "UNKNOWN"
    if score < 4.0:
        return "LOW"
    if score < 7.0:
        return "MEDIUM"
    if score < 9.0:
        return "HIGH"
    return "CRITICAL"


def safe_corr(x: pd.Series, y: pd.Series) -> dict[str, float | int]:
    data = pd.DataFrame({"x": x.astype(float), "y": y.astype(float)}).dropna()
    if len(data) < 2 or data["x"].nunique() < 2 or data["y"].nunique() < 2:
        return {"n": int(len(data)), "pearson_r": np.nan, "pearson_p": np.nan, "spearman_rho": np.nan, "spearman_p": np.nan}
    pearson_val = float(data["x"].corr(data["y"], method="pearson"))
    spearman_val = float(data["x"].rank(method="average").corr(data["y"].rank(method="average"), method="pearson"))
    return {
        "n": int(len(data)),
        "pearson_r": pearson_val,
        "pearson_p": approx_two_sided_p(pearson_val, len(data)),
        "spearman_rho": spearman_val,
        "spearman_p": approx_two_sided_p(spearman_val, len(data)),
    }


def approx_two_sided_p(corr: float, n: int) -> float:
    if pd.isna(corr) or n < 3:
        return np.nan
    corr = max(min(float(corr), 0.999999), -0.999999)
    statistic = abs(corr) * sqrt((n - 2) / max(1e-12, 1 - corr * corr))
    return float(erfc(statistic / sqrt(2)))


def load_crate_name_to_id(path: str | Path) -> dict[str, int]:
    crates = pd.read_csv(path, usecols=["id", "name"])
    crates["package"] = crates["name"].astype(str).str.strip().str.lower()
    crates["id"] = crates["id"].astype(int)
    return dict(zip(crates["package"], crates["id"]))


def load_rank_maps(importance_path: str | Path, replacement_path: str | Path) -> tuple[dict[str, float], dict[str, float]]:
    imp = pd.read_csv(importance_path, usecols=["crate_name", "importance"])
    imp["crate_name"] = imp["crate_name"].astype(str).str.strip().str.lower()
    imp["importance_rank_pct"] = imp["importance"].rank(method="average", pct=True, ascending=False)

    repl = pd.read_csv(replacement_path, usecols=["crate_name", "replacement_metric"])
    repl["crate_name"] = repl["crate_name"].astype(str).str.strip().str.lower()
    repl["replacement_rank_pct"] = repl["replacement_metric"].rank(method="average", pct=True, ascending=False)

    return (
        dict(zip(imp["crate_name"], imp["importance_rank_pct"])),
        dict(zip(repl["crate_name"], repl["replacement_rank_pct"])),
    )


def collect_versions_for_crates(path: str | Path, target_ids: Iterable[int], chunksize: int) -> pd.DataFrame:
    target_ids = set(int(x) for x in target_ids)
    pieces = []
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        if "crate_id" not in chunk.columns:
            raise RuntimeError("versions.csv missing crate_id column")
        mask = chunk["crate_id"].isin(target_ids)
        if not mask.any():
            continue
        sub = chunk.loc[mask].copy()
        for col in ("updated_at", "created_at", "published_at"):
            if col in sub.columns:
                sub[col] = pd.to_datetime(sub[col], errors="coerce", utc=True)
        pieces.append(sub)
    if not pieces:
        return pd.DataFrame(columns=["crate_id", "updated_at", "created_at"])
    versions = pd.concat(pieces, ignore_index=True)
    versions["crate_id"] = versions["crate_id"].astype(int)
    if "updated_at" not in versions.columns:
        versions["updated_at"] = pd.NaT
    if "created_at" not in versions.columns:
        versions["created_at"] = pd.NaT
    versions["release_time"] = versions["updated_at"].fillna(versions["created_at"])
    return versions


def last_updates_as_of(versions: pd.DataFrame, ref_date: pd.Timestamp) -> pd.Series:
    valid = versions[versions["release_time"].notna() & (versions["release_time"] <= ref_date)].copy()
    if valid.empty:
        return pd.Series(dtype="datetime64[ns, UTC]")
    return valid.sort_values("release_time").groupby("crate_id")["release_time"].last()


def build_window_rows(
    adv_all: pd.DataFrame,
    window_id: str,
    start: str,
    end: str,
    crate_name_to_id: dict[str, int],
    importance_map: dict[str, float],
    replacement_map: dict[str, float],
    versions: pd.DataFrame,
) -> pd.DataFrame:
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    adv = adv_all[(adv_all["published_at"] >= start_ts) & (adv_all["published_at"] <= end_ts)].copy()
    if adv.empty:
        return adv

    adv["severity_numeric"] = adv.apply(map_severity, axis=1)
    adv["crate_id"] = adv["package"].map(crate_name_to_id)
    adv["importance_rank_pct"] = adv["package"].map(importance_map).astype(float)
    adv["replacement_rank_pct"] = adv["package"].map(replacement_map).astype(float)

    last_updates = last_updates_as_of(versions, start_ts)
    adv["last_update_at"] = adv["crate_id"].map(last_updates)
    adv["update_age_days"] = (start_ts - adv["last_update_at"]).dt.days.astype(float)
    adv["update_age_rank_pct"] = adv["update_age_days"].rank(method="average", pct=True, ascending=False)

    adv = adv[adv["update_age_rank_pct"].notna()].copy()
    if adv.empty:
        return adv

    adv = adv.sort_values(["package", "severity_numeric", "published_at"], ascending=[True, False, False])
    adv = adv.drop_duplicates(subset=["package"], keep="first").copy()

    adv["importance_norm"] = 1 - adv["importance_rank_pct"]
    adv["update_age_norm"] = 1 - adv["update_age_rank_pct"]
    adv["replacement_norm"] = 1 - adv["replacement_rank_pct"]
    adv["combined_metric"] = adv["importance_norm"] + adv["update_age_norm"] + adv["replacement_norm"]
    adv["severity_for_corr"] = adv["severity_numeric"]
    adv["severity_bucket"] = adv["severity_for_corr"].apply(severity_bucket)
    adv["window_id"] = window_id
    adv["window_start"] = start
    adv["window_end"] = end
    return adv


def correlation_rows(df: pd.DataFrame, filtered_label: str) -> list[dict[str, object]]:
    y = df["severity_for_corr"]
    specs = [
        ("combined_metric", "Combined metric"),
        ("importance_norm", "Dependency criticality"),
        ("update_age_norm", "Maintenance status"),
        ("replacement_norm", "Replacement capacity"),
    ]
    rows = []
    for metric, label in specs:
        corr = safe_corr(df[metric], y)
        rows.append({"scope": filtered_label, "metric": metric, "metric_label": label, **corr})
    for x_metric, y_metric, label in [
        ("importance_norm", "update_age_norm", "R1 vs R2"),
        ("importance_norm", "replacement_norm", "R1 vs R3"),
        ("update_age_norm", "replacement_norm", "R2 vs R3"),
    ]:
        corr = safe_corr(df[x_metric], df[y_metric])
        rows.append({"scope": filtered_label, "metric": label, "metric_label": "Dimension independence", **corr})
    return rows


def save_plot(df: pd.DataFrame, output_dir: Path, title: str) -> None:
    if len(df) < 2:
        return
    colors = {"LOW": "#2ecc71", "MEDIUM": "#f39c12", "HIGH": "#e74c3c", "CRITICAL": "#8b0000", "UNKNOWN": "#95a5a6"}
    markers = {"LOW": "o", "MEDIUM": "s", "HIGH": "^", "CRITICAL": "D", "UNKNOWN": "x"}
    plt.figure(figsize=(10, 7))
    for bucket in ["LOW", "MEDIUM", "HIGH", "CRITICAL", "UNKNOWN"]:
        part = df[df["severity_bucket"] == bucket]
        if part.empty:
            continue
        plt.scatter(
            part["severity_for_corr"],
            part["combined_metric"].abs(),
            s=120,
            color=colors[bucket],
            marker=markers[bucket],
            edgecolors="black",
            linewidth=0.5,
            alpha=0.75,
            label=bucket,
        )
    plt.xlabel("Severity Score (CVSS)")
    plt.ylabel("Hazard Level Metric")
    plt.title(title)
    plt.grid(alpha=0.3, linestyle="--")
    plt.legend(title="Severity Level", loc="best")
    plt.tight_layout()
    plt.savefig(output_dir / "combined_metric_scatter.png", dpi=300)
    plt.savefig(output_dir / "combined_metric_scatter.pdf")
    plt.close()


def run_window(df: pd.DataFrame, window_dir: Path, top_misfit: int) -> dict[str, object]:
    window_dir.mkdir(parents=True, exist_ok=True)
    df = df[df["severity_for_corr"].notna() & df["combined_metric"].notna()].copy()
    df.to_csv(window_dir / "validation_rows.csv", index=False)

    corr_df = pd.DataFrame(correlation_rows(df, "all_rows"))
    top_n = min(top_misfit, max(len(df) - 2, 0))
    top_misfits = pd.DataFrame()
    filtered = df.copy()
    if top_n > 0 and len(df) >= 3:
        coeffs = np.polyfit(df["combined_metric"].astype(float), df["severity_for_corr"].astype(float), 1)
        df = df.copy()
        df["predicted_severity"] = np.polyval(coeffs, df["combined_metric"].astype(float))
        df["residual"] = df["severity_for_corr"] - df["predicted_severity"]
        df["abs_residual"] = df["residual"].abs()
        top_misfits = df.nlargest(top_n, "abs_residual").copy()
        filtered = df.drop(top_misfits.index).copy()
        corr_df = pd.concat([corr_df, pd.DataFrame(correlation_rows(filtered, f"after_removing_top_{top_n}_misfits"))], ignore_index=True)

    top_misfits.to_csv(window_dir / "top_misfits.csv", index=False)
    filtered.to_csv(window_dir / "filtered_rows.csv", index=False)
    corr_df.to_csv(window_dir / "correlations.csv", index=False)
    save_plot(df, window_dir, f"{df['window_id'].iloc[0]}: Combined Metric vs Severity")

    bucket_counts = df["severity_bucket"].value_counts().reindex(["LOW", "MEDIUM", "HIGH", "CRITICAL", "UNKNOWN"], fill_value=0)
    main = corr_df[(corr_df["scope"] == "all_rows") & (corr_df["metric"] == "combined_metric")].iloc[0].to_dict()
    filtered_main = corr_df[corr_df["metric"].eq("combined_metric") & corr_df["scope"].ne("all_rows")]
    filtered_dict = filtered_main.iloc[0].to_dict() if not filtered_main.empty else {}

    report_lines = [
        f"# {df['window_id'].iloc[0]}",
        "",
        f"- Advisory window: `{df['window_start'].iloc[0]}` to `{df['window_end'].iloc[0]}`",
        f"- Rows after highest-severity-per-crate reduction: `{len(df)}`",
        f"- Unique packages: `{df['package'].nunique()}`",
        f"- Severity buckets: " + ", ".join(f"{k}={int(v)}" for k, v in bucket_counts.items()),
        f"- Combined metric Spearman rho: `{main['spearman_rho']:.4f}` (p=`{main['spearman_p']:.4g}`)",
        f"- Combined metric Pearson r: `{main['pearson_r']:.4f}` (p=`{main['pearson_p']:.4g}`)",
    ]
    if filtered_dict:
        report_lines.extend(
            [
                f"- Filtered Spearman rho: `{filtered_dict['spearman_rho']:.4f}` (p=`{filtered_dict['spearman_p']:.4g}`)",
                f"- Filtered Pearson r: `{filtered_dict['pearson_r']:.4f}` (p=`{filtered_dict['pearson_p']:.4g}`)",
            ]
        )
    (window_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {
        "window_id": df["window_id"].iloc[0],
        "window_start": df["window_start"].iloc[0],
        "window_end": df["window_end"].iloc[0],
        "rows": len(df),
        "unique_packages": int(df["package"].nunique()),
        "low": int(bucket_counts["LOW"]),
        "medium": int(bucket_counts["MEDIUM"]),
        "high": int(bucket_counts["HIGH"]),
        "critical": int(bucket_counts["CRITICAL"]),
        "combined_pearson_r": main["pearson_r"],
        "combined_pearson_p": main["pearson_p"],
        "combined_spearman_rho": main["spearman_rho"],
        "combined_spearman_p": main["spearman_p"],
        "filtered_rows": int(filtered_dict.get("n", np.nan)) if filtered_dict else np.nan,
        "filtered_spearman_rho": filtered_dict.get("spearman_rho", np.nan),
        "filtered_spearman_p": filtered_dict.get("spearman_p", np.nan),
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading advisories: {args.advisories}")
    adv = load_advisories(args.advisories)
    adv["severity_numeric"] = adv.apply(map_severity, axis=1)

    print("Loading crate and metric maps...")
    crate_name_to_id = load_crate_name_to_id(args.crates)
    importance_map, replacement_map = load_rank_maps(args.importance, args.replacement)
    adv["crate_id"] = adv["package"].map(crate_name_to_id)

    min_start = pd.Timestamp(min(start for _, start, _ in WINDOWS), tz="UTC")
    max_end = pd.Timestamp(max(end for _, _, end in WINDOWS), tz="UTC") + pd.Timedelta(days=1)
    needed = adv[(adv["published_at"] >= min_start) & (adv["published_at"] < max_end)]["crate_id"].dropna().astype(int).unique()
    print(f"Collecting versions for {len(needed)} advisory crates...")
    versions = collect_versions_for_crates(args.versions, needed, args.chunksize)
    print(f"Version rows retained: {len(versions)}")

    summaries = []
    for window_id, start, end in WINDOWS:
        print(f"\nRunning window {window_id}: {start} to {end}")
        rows = build_window_rows(adv, window_id, start, end, crate_name_to_id, importance_map, replacement_map, versions)
        if rows.empty:
            print("  No valid rows.")
            continue
        summary = run_window(rows, output_dir / window_id, args.top_misfit)
        summaries.append(summary)
        print(f"  Rows={summary['rows']} Spearman={summary['combined_spearman_rho']:.4f} p={summary['combined_spearman_p']:.4g}")

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(output_dir / "summary.csv", index=False)
    lines = ["# Combined Metric Time-Window Validation", ""]
    lines.append("Note: correlation coefficients are Pearson/Spearman; p-values are approximate because SciPy is not required by this script.")
    lines.append("")
    if not summary_df.empty:
        cols = ["window_id", "window_start", "window_end", "rows", "critical", "combined_spearman_rho", "combined_spearman_p", "filtered_spearman_rho"]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, row in summary_df[cols].iterrows():
            values = []
            for col in cols:
                value = row[col]
                if isinstance(value, float):
                    values.append(f"{value:.4g}")
                else:
                    values.append(str(value))
            lines.append("| " + " | ".join(values) + " |")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved summary to {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
