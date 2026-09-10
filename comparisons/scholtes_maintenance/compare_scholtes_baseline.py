"""Compare a Scholtes-inspired 295-day inactivity rule with the saved Mamba run.

The original Scholtes et al. operationalization concerns whether an individual
developer is still an active team member.  This script deliberately treats the
295-day window as a simple *package-level adaptation*: a package is predicted
to be inactive when its repository has had no GitHub PushEvent for at least
295 days at the observation cutoff.

All comparison artifacts are written beside this script, outside experiment/code.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds


HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parents[1]
PIPELINE_PATH = EXPERIMENT_DIR / "code" / "maintenance_activity_reviewer_experiments.py"
DEFAULT_MONTHLY_DIR = EXPERIMENT_DIR / "data" / "monthly-new" / "monthly"
DEFAULT_PARQUET_DIR = EXPERIMENT_DIR / "data" / "gha_parquet" / "gha_parquet"
DEFAULT_MAMBA_DIR = EXPERIMENT_DIR / "result" / "maintenance_reviewer_latest_mamba"
DEFAULT_OUTPUT_DIR = HERE / "results"

THRESHOLD_DAYS = 295
OBSERVATION_CUTOFF = datetime(2026, 4, 1, tzinfo=timezone.utc)
ARCHIVE_COVERAGE_START = datetime(2023, 1, 1, tzinfo=timezone.utc)
SEED = 42
TEST_SIZE = 0.2


def load_pipeline_module():
    spec = importlib.util.spec_from_file_location("maintenance_reviewer_pipeline", PIPELINE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import pipeline: {PIPELINE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_saved_mamba_metrics(mamba_dir: Path) -> dict[str, Any]:
    path = mamba_dir / "maintenance_experiment_metrics.csv"
    rows = list(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))
    matching = [
        row
        for row in rows
        if row["model"] == "mamba"
        and row["label_scheme"] == "maintainer_response"
        and row["feature_set"] == "role_aware"
    ]
    if len(matching) != 1:
        raise RuntimeError(f"Expected one saved Mamba row in {path}, found {len(matching)}")
    return matching[0]


def load_or_scan_last_pushes(
    parquet_dir: Path,
    cache_path: Path,
    refresh_cache: bool,
) -> dict[str, pd.Timestamp]:
    if cache_path.exists() and not refresh_cache:
        cached = pd.read_csv(cache_path, parse_dates=["last_push_at"])
        return dict(zip(cached["repo"], cached["last_push_at"]))

    dataset = ds.dataset(parquet_dir, format="parquet", partitioning="hive")
    timestamp_type = pa.timestamp("ms", tz="UTC")
    event_filter = (
        (ds.field("event_type") == "PushEvent")
        & (ds.field("created_at") < pa.scalar(OBSERVATION_CUTOFF, type=timestamp_type))
    )
    scanner = dataset.scanner(
        columns=["repo_key", "created_at"],
        filter=event_filter,
        batch_size=262_144,
        use_threads=True,
    )

    last_push: dict[str, pd.Timestamp] = {}
    for batch_number, batch in enumerate(scanner.to_batches(), start=1):
        frame = batch.to_pandas()
        maxima = frame.groupby("repo_key", sort=False)["created_at"].max()
        for repo, stamp in maxima.items():
            previous = last_push.get(repo)
            if previous is None or stamp > previous:
                last_push[repo] = stamp
        if batch_number % 100 == 0:
            print(f"Scanned {batch_number:,} PushEvent batches; {len(last_push):,} repositories seen.")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        sorted(last_push.items()), columns=["repo", "last_push_at"]
    ).to_csv(cache_path, index=False)
    return last_push


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "balanced_accuracy": (recall + specificity) / 2,
        "roc_auc": pipeline.roc_auc(y_true, scores),
        "pr_auc": pipeline.average_precision(y_true, scores),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def saved_mamba_comparison_row(row: dict[str, Any]) -> dict[str, Any]:
    tp, tn, fp, fn = (int(row[key]) for key in ("tp", "tn", "fp", "fn"))
    recall = float(row["recall"])
    specificity = tn / (tn + fp)
    return {
        "method": "Mamba (saved reviewer experiment)",
        "positive_class": "maintained (future maintainer response)",
        "decision_rule": "maintenance_probability >= 0.5",
        "precision": float(row["precision"]),
        "recall": recall,
        "f1": float(row["f1"]),
        "balanced_accuracy": (recall + specificity) / 2,
        "roc_auc": float(row["roc_auc"]),
        "pr_auc": float(row["pr_auc"]),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n_test": int(row["n_test"]),
    }


def fmt(value: float) -> str:
    return f"{value:.4f}"


def write_report(path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    baseline, mamba = rows
    lines = [
        "# Scholtes-inspired maintenance baseline versus Mamba",
        "",
        "The positive class in this table is **maintained**, defined by the existing future "
        "`maintainer_response` label. The Scholtes-inspired rule predicts the complementary "
        "inactive class when `days_since_last_commit >= 295`.",
        "",
        "| Method | Precision | Recall | F1 | Balanced accuracy | ROC-AUC | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {fmt(row['precision'])} | {fmt(row['recall'])} | "
            f"{fmt(row['f1'])} | {fmt(row['balanced_accuracy'])} | "
            f"{fmt(row['roc_auc'])} | {fmt(row['pr_auc'])} |"
        )
    lines += [
        "",
        f"Test repositories: {mamba['n_test']:,}; maintained: {metadata['positive_test']:,}; "
        f"inactive: {mamba['n_test'] - metadata['positive_test']:,}.",
        "",
        "## Interpretation",
        "",
        f"The threshold is an informative but deliberately narrow baseline. Relative to it, "
        f"Mamba changes F1 by {mamba['f1'] - baseline['f1']:+.4f}, balanced accuracy by "
        f"{mamba['balanced_accuracy'] - baseline['balanced_accuracy']:+.4f}, ROC-AUC by "
        f"{mamba['roc_auc'] - baseline['roc_auc']:+.4f}, and PR-AUC by "
        f"{mamba['pr_auc'] - baseline['pr_auc']:+.4f}.",
        "",
        "## Methodological qualification",
        "",
        "Scholtes, Mavrodiev, and Schweitzer used 295 days to operationalize whether an "
        "individual developer remained an active team member, based on the empirical "
        "distribution of consecutive commits. Applying the same duration to an entire "
        "package is therefore an adaptation, not a direct reproduction of their outcome.",
        "",
        "Here, `days_since_last_commit` is measured from the most recent repository "
        "`PushEvent` before 2026-04-01. A PushEvent is an observable proxy for a commit "
        "arrival, not the commit author's internal Git timestamp. Repositories with no "
        "observed push since archive coverage began on 2023-01-01 are known to exceed "
        "295 days and are included in the threshold evaluation; their continuous scores "
        "are right-censored at the coverage duration.",
        "",
        "Primary source: Scholtes, Mavrodiev, and Schweitzer (2016), "
        "*From Aristotle to Ringelmann*, Empirical Software Engineering, "
        "https://doi.org/10.1007/s10664-015-9406-4.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved = load_saved_mamba_metrics(args.mamba_dir)
    metadata_path = args.mamba_dir / "maintenance_experiment_metadata.json"
    saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    months = saved_metadata["months_loaded"]
    train_months = months[:20]
    future_months = months[20:24]
    if train_months[-1] != "2026_03" or future_months != ["2026_04", "2026_05", "2026_06", "2026_07"]:
        raise RuntimeError("Saved Mamba month layout is not the expected latest 20+4 window.")

    repo_timeseries, _, _ = pipeline.load_monthly_activity(
        args.monthly_dir, months=set(months), max_repos=None
    )
    repos = sorted(repo_timeseries)
    y_maintained = pipeline.build_labels(
        repo_timeseries, repos, future_months, "maintainer_response"
    )
    train_idx, test_idx = pipeline.stratified_train_test_split(
        y_maintained, test_size=TEST_SIZE, seed=SEED
    )

    expected = {
        "n_repos": int(saved["n_repos"]),
        "n_train": int(saved["n_train"]),
        "n_test": int(saved["n_test"]),
        "positive_train": int(saved["positive_train"]),
        "positive_test": int(saved["positive_test"]),
    }
    observed = {
        "n_repos": len(repos),
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "positive_train": int(y_maintained[train_idx].sum()),
        "positive_test": int(y_maintained[test_idx].sum()),
    }
    if observed != expected:
        raise RuntimeError(f"Reconstructed split does not match saved Mamba run: {observed} != {expected}")

    cache_path = args.output_dir / "last_push_before_cutoff.csv"
    last_push = load_or_scan_last_pushes(args.parquet_dir, cache_path, args.refresh_cache)
    coverage_days = (OBSERVATION_CUTOFF - ARCHIVE_COVERAGE_START).days
    days = np.empty(len(repos), dtype=np.float64)
    observed_push = np.zeros(len(repos), dtype=bool)
    last_push_strings: list[str] = []
    for index, repo in enumerate(repos):
        stamp = last_push.get(repo)
        if stamp is None or pd.isna(stamp):
            days[index] = coverage_days
            last_push_strings.append("")
        else:
            py_stamp = stamp.to_pydatetime()
            days[index] = max(0.0, (OBSERVATION_CUTOFF - py_stamp).total_seconds() / 86_400)
            observed_push[index] = True
            last_push_strings.append(stamp.isoformat())

    # Existing label orientation is retained so every Mamba metric is directly comparable.
    pred_maintained = (days < THRESHOLD_DAYS).astype(np.int64)
    maintained_score = np.exp(-days / THRESHOLD_DAYS)
    baseline_metric = binary_metrics(
        y_maintained[test_idx], pred_maintained[test_idx], maintained_score[test_idx]
    )
    baseline_row = {
        "method": "Scholtes-inspired 295-day rule",
        "positive_class": "maintained (future maintainer response)",
        "decision_rule": "inactive if days_since_last_commit >= 295",
        **baseline_metric,
        "n_test": len(test_idx),
    }
    mamba_row = saved_mamba_comparison_row(saved)
    rows = [baseline_row, mamba_row]

    pd.DataFrame(rows).to_csv(args.output_dir / "comparison_metrics.csv", index=False)
    test_frame = pd.DataFrame(
        {
            "repo": np.asarray(repos)[test_idx],
            "future_maintained_label": y_maintained[test_idx],
            "future_inactive_label": 1 - y_maintained[test_idx],
            "last_push_at": np.asarray(last_push_strings, dtype=object)[test_idx],
            "last_push_observed": observed_push[test_idx],
            "days_since_last_commit": days[test_idx],
            "days_since_last_commit_is_lower_bound": ~observed_push[test_idx],
            "scholtes_predicted_inactive": 1 - pred_maintained[test_idx],
            "scholtes_predicted_maintained": pred_maintained[test_idx],
            "scholtes_maintenance_score": maintained_score[test_idx],
        }
    ).sort_values("repo")
    test_frame.to_csv(args.output_dir / "test_predictions.csv", index=False)

    comparison_metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "comparison_script": str(Path(__file__).resolve()),
        "saved_mamba_metrics": str((args.mamba_dir / "maintenance_experiment_metrics.csv").resolve()),
        "same_split_verified": True,
        "seed": SEED,
        "test_size": TEST_SIZE,
        "train_months": train_months,
        "future_label_months": future_months,
        "observation_cutoff": OBSERVATION_CUTOFF.isoformat(),
        "threshold_days": THRESHOLD_DAYS,
        "archive_coverage_start": ARCHIVE_COVERAGE_START.isoformat(),
        "days_since_last_commit_proxy": "days since most recent GitHub PushEvent",
        "no_observed_push_policy": f"right-censored at {coverage_days} days; necessarily beyond 295-day threshold",
        "repos_without_observed_push_in_test": int((~observed_push[test_idx]).sum()),
        **observed,
    }
    (args.output_dir / "comparison_metadata.json").write_text(
        json.dumps(comparison_metadata, indent=2), encoding="utf-8"
    )
    write_report(args.output_dir / "comparison_report.md", rows, comparison_metadata)

    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Results written to {args.output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monthly-dir", type=Path, default=DEFAULT_MONTHLY_DIR)
    parser.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--mamba-dir", type=Path, default=DEFAULT_MAMBA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--refresh-cache", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    pipeline = load_pipeline_module()
    run(parse_args())
