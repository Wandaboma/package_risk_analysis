#!/usr/bin/env python3
"""Leakage-free temporal validation of future maintenance inactivity.

A maintenance-hazard model is trained on earlier 24-month history / 6-month
outcome windows. It is then frozen and evaluated at the 2025-11 snapshot:
features use 2023-12..2025-11 and the outcome uses 2025-12..2026-05.
Future inactivity means no push/commit, PR, or release activity in all six
outcome months. Only repositories active during the final six history months
are included in the at-risk cohort.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import f as f_distribution
from scipy.stats import norm, pearsonr, spearmanr, t as t_distribution

from validate_supply_chain_outcomes import (
    auc,
    average_precision,
    coefficient_row,
    fit_logistic,
    standardize_design,
)

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
RESULT = BASE / "result"
CORE_ACTIVITY = [
    "push_events",
    "push_commits",
    "prs_opened",
    "prs_closed",
    "prs_merged",
    "releases_created",
    "releases_published",
]
FEATURE_NAMES = [
    *(f"log_total_{name}" for name in CORE_ACTIVITY),
    "active_months_24m",
    "months_since_last_activity",
    "log_recent_6m_activity",
    "recent_vs_prior_rate_log_ratio",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monthly-dir", type=Path, default=DATA / "monthly-new" / "monthly")
    parser.add_argument("--crates", type=Path, default=DATA / "crates.csv")
    parser.add_argument("--stars", type=Path, default=DATA / "crates_with_stars.csv")
    parser.add_argument("--importance", type=Path, default=RESULT / "all_crates_importance_processed.csv")
    parser.add_argument("--scores", type=Path, default=RESULT / "crate_combined_criticality.csv")
    parser.add_argument("--packages", type=Path, default=None,
                        help="Optional CSV defining the cohort; expects package or crate_name.")
    parser.add_argument("--advisories", type=Path, default=DATA / "rust_advisories_stream_20260818.jsonl")
    parser.add_argument("--output-dir", type=Path, default=RESULT / "future_maintenance_inactivity_2025_11")
    parser.add_argument("--ridge", type=float, default=0.01)
    return parser.parse_args()


def normalize_repo(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    text = value.strip().lower().strip("\"'")
    if text.startswith("github:"):
        suffix = text.split(":", 1)[1]
    elif "github.com/" in text:
        suffix = text.split("github.com/", 1)[1]
    else:
        return ""
    suffix = suffix.split("?", 1)[0].split("#", 1)[0].strip("/")
    if suffix.endswith(".git"):
        suffix = suffix[:-4]
    parts = [part for part in suffix.split("/") if part]
    return f"github:{parts[0]}/{parts[1]}" if len(parts) >= 2 else ""


def month_range(start: str, end: str) -> list[str]:
    return [stamp.strftime("%Y_%m") for stamp in pd.period_range(start, end, freq="M")]


def load_repository_cohort(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, int]]:
    score_names = pd.read_csv(args.scores, usecols=["crate_name"])
    wanted = set(score_names["crate_name"].astype(str).str.strip().str.lower())
    requested = wanted
    if args.packages is not None:
        package_frame = pd.read_csv(args.packages, low_memory=False)
        package_column = "package" if "package" in package_frame else "crate_name"
        if package_column not in package_frame:
            raise ValueError("Package filter requires a package or crate_name column")
        requested = set(package_frame[package_column].astype(str).str.strip().str.lower())
        wanted = requested

    crates = pd.read_csv(args.crates, usecols=["name", "repository", "created_at"], low_memory=False)
    crates["crate_name"] = crates["name"].astype(str).str.strip().str.lower()
    crates = crates[crates["crate_name"].isin(wanted)].copy()
    matched_packages = int(crates["crate_name"].nunique())
    crates["repo"] = crates["repository"].map(normalize_repo)
    crates["created_at"] = pd.to_datetime(crates["created_at"], errors="coerce", utc=True)
    crates = crates[crates["repo"].ne("")]
    packages_with_github = int(crates["crate_name"].nunique())

    importance = pd.read_csv(args.importance, usecols=["crate_name", "downloads_window"])
    importance["crate_name"] = importance["crate_name"].astype(str).str.strip().str.lower()
    importance["downloads_window"] = pd.to_numeric(importance["downloads_window"], errors="coerce").fillna(0)
    crates = crates.merge(importance, on="crate_name", how="left")

    stars = pd.read_csv(args.stars, usecols=["name", "github_stars"], low_memory=False)
    stars["crate_name"] = stars["name"].astype(str).str.strip().str.lower()
    stars["github_stars"] = pd.to_numeric(stars["github_stars"], errors="coerce").fillna(0)
    stars = stars.groupby("crate_name", as_index=False)["github_stars"].max()
    crates = crates.merge(stars, on="crate_name", how="left")

    # One independent unit per repository; represent monorepos by their most-downloaded crate.
    crates = crates.sort_values(["repo", "downloads_window"], ascending=[True, False])
    crates = crates.drop_duplicates("repo").reset_index(drop=True)
    diagnostics = {
        "requested_packages": int(len(requested)),
        "matched_packages": matched_packages,
        "packages_with_github_repository": packages_with_github,
        "unique_repositories": int(len(crates)),
    }
    return crates, diagnostics


def load_activity_tensor(monthly_dir: Path, repos: list[str], months: list[str]) -> np.ndarray:
    repo_index = {repo: idx for idx, repo in enumerate(repos)}
    tensor = np.zeros((len(repos), len(months), len(CORE_ACTIVITY)), dtype=np.float32)
    for month_idx, month in enumerate(months):
        path = monthly_dir / f"delta_{month}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing required monthly activity file: {path}")
        print(f"Loading {path.name} ...")
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        for repo, activity in data.items():
            idx = repo_index.get(repo.lower())
            if idx is None or not isinstance(activity, dict):
                continue
            for feature_idx, key in enumerate(CORE_ACTIVITY):
                value = activity.get(key, 0)
                if isinstance(value, list):
                    value = len(value)
                try:
                    tensor[idx, month_idx, feature_idx] = max(0.0, float(value or 0))
                except (TypeError, ValueError):
                    pass
    return tensor


def window_features(tensor: np.ndarray, months: list[str], cutoff_month: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cutoff_idx = months.index(cutoff_month)
    history = tensor[:, cutoff_idx - 23:cutoff_idx + 1, :]
    future = tensor[:, cutoff_idx + 1:cutoff_idx + 7, :]
    if history.shape[1] != 24 or future.shape[1] != 6:
        raise ValueError(f"Incomplete 24+6 window for cutoff {cutoff_month}")

    totals = history.sum(axis=1)
    monthly_any = history.sum(axis=2) > 0
    active_months = monthly_any.sum(axis=1)
    reverse_any = monthly_any[:, ::-1]
    has_activity = reverse_any.any(axis=1)
    recency = np.where(has_activity, reverse_any.argmax(axis=1), 24)
    recent = history[:, -6:, :].sum(axis=(1, 2))
    prior = history[:, :18, :].sum(axis=(1, 2)) / 3.0
    trend = np.log((recent + 1.0) / (prior + 1.0))
    X = np.column_stack([
        np.log1p(totals), active_months, recency, np.log1p(recent), trend
    ]).astype(np.float64)
    at_risk = recent > 0
    inactive = (future.sum(axis=(1, 2)) == 0).astype(int)
    return X, inactive, at_risk


def fit_ridge_logistic(X: np.ndarray, y: np.ndarray, ridge: float) -> dict[str, Any]:
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale < 1e-12] = 1.0
    Z = np.column_stack([np.ones(len(X)), (X - mean) / scale])

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(Z @ beta, -35, 35)
        penalty = 0.5 * ridge * np.square(beta[1:]).sum()
        loss = np.logaddexp(0, eta).sum() - y @ eta + penalty
        gradient = Z.T @ (expit(eta) - y)
        gradient[1:] += ridge * beta[1:]
        return float(loss), gradient

    result = minimize(lambda b: objective(b), np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B")
    return {"beta": result.x, "mean": mean, "scale": scale,
            "converged": bool(result.success)}


def ridge_predict(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    Z = np.column_stack([np.ones(len(X)), (X - model["mean"]) / model["scale"]])
    return expit(np.clip(Z @ model["beta"], -35, 35))


def add_controls(frame: pd.DataFrame, advisories_path: Path) -> pd.DataFrame:
    cutoff = pd.Timestamp("2025-12-01T00:00:00Z")
    frame = frame.copy()
    frame["log_downloads"] = np.log1p(frame["downloads_window"].fillna(0).clip(lower=0))
    frame["log_stars"] = np.log1p(frame["github_stars"].fillna(0).clip(lower=0))
    frame["age_years"] = ((cutoff - frame["created_at"]).dt.total_seconds() / 86400 / 365.25)
    frame["age_years"] = frame["age_years"].fillna(frame["age_years"].median()).clip(lower=0)

    advisories = pd.read_json(advisories_path, lines=True)
    advisories["crate_name"] = advisories["package"].astype(str).str.strip().str.lower()
    advisories["published_at"] = pd.to_datetime(advisories["publishedAt"], errors="coerce", utc=True)
    prior = advisories[advisories["published_at"].lt(cutoff)]
    counts = prior.groupby("crate_name")["ghsaId"].nunique()
    frame["prior_advisories"] = frame["crate_name"].map(counts).fillna(0)
    frame["log_prior_advisories"] = np.log1p(frame["prior_advisories"])
    prior_cvss = prior.groupby("crate_name")["cvss_score"].max()
    frame["prior_max_cvss"] = frame["crate_name"].map(prior_cvss).fillna(0)
    return frame


def complete_coefficient_table(model: dict[str, Any], predictors: list[str]) -> pd.DataFrame:
    rows = []
    names = ["intercept", *predictors]
    for index, name in enumerate(names):
        beta = float(model["beta"][index])
        se = float(model["se"][index])
        z = beta / se if se > 0 else np.nan
        rows.append({
            "predictor": name,
            "coefficient": beta,
            "odds_ratio": float(np.exp(beta)),
            "ci_low": float(np.exp(beta - 1.96 * se)),
            "ci_high": float(np.exp(beta + 1.96 * se)),
            "p_value": float(2 * norm.sf(abs(z))) if np.isfinite(z) else np.nan,
            "standardization": "none" if name == "intercept" else "per 1 SD increase",
        })
    return pd.DataFrame(rows)


def correlation_table(frame: pd.DataFrame, outcome: str, predictors: list[str]) -> pd.DataFrame:
    rows = []
    y = frame[outcome].to_numpy(float)
    for predictor in predictors:
        x = frame[predictor].to_numpy(float)
        pearson_r, pearson_p = pearsonr(x, y)
        spearman_rho, spearman_p = spearmanr(x, y)
        rows.append({
            "predictor": predictor,
            "pearson_r": float(pearson_r),
            "pearson_p": float(pearson_p),
            "spearman_rho": float(spearman_rho),
            "spearman_p": float(spearman_p),
        })
    return pd.DataFrame(rows)


def fit_ordinary_least_squares(frame: pd.DataFrame, outcome: str,
                               predictors: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fit a conventional OLS linear-probability model with classical standard errors."""
    X_raw = frame[predictors].to_numpy(float)
    means = X_raw.mean(axis=0)
    scales = X_raw.std(axis=0)
    scales[scales < 1e-12] = 1.0
    X = np.column_stack([np.ones(len(frame)), (X_raw - means) / scales])
    y = frame[outcome].to_numpy(float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    residuals = y - X @ beta
    n, parameter_count = X.shape
    residual_df = n - parameter_count
    rss = float(residuals @ residuals)
    tss = float(np.square(y - y.mean()).sum())
    residual_variance = rss / residual_df
    covariance = residual_variance * np.linalg.pinv(X.T @ X)
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0))
    t_values = beta / standard_errors
    p_values = 2 * t_distribution.sf(np.abs(t_values), residual_df)
    critical = float(t_distribution.ppf(0.975, residual_df))

    names = ["intercept", *predictors]
    table = pd.DataFrame({
        "predictor": names,
        "coefficient": beta,
        "std_error": standard_errors,
        "t_value": t_values,
        "p_value": p_values,
        "ci_low": beta - critical * standard_errors,
        "ci_high": beta + critical * standard_errors,
        "standardization": ["none", *(["per 1 SD increase"] * len(predictors))],
    })
    r_squared = 1 - rss / tss
    adjusted_r_squared = 1 - (1 - r_squared) * (n - 1) / residual_df
    predictor_count = parameter_count - 1
    f_statistic = ((tss - rss) / predictor_count) / (rss / residual_df)
    diagnostics = {
        "observations": int(n),
        "predictors": int(predictor_count),
        "residual_df": int(residual_df),
        "r_squared": float(r_squared),
        "adjusted_r_squared": float(adjusted_r_squared),
        "f_statistic": float(f_statistic),
        "f_p_value": float(f_distribution.sf(f_statistic, predictor_count, residual_df)),
        "residual_standard_error": float(np.sqrt(residual_variance)),
    }
    return table, diagnostics


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cohort, filter_diagnostics = load_repository_cohort(args)
    months = month_range("2023-01", "2026-05")
    tensor = load_activity_tensor(args.monthly_dir, cohort["repo"].tolist(), months)

    train_X_parts, train_y_parts = [], []
    train_cutoffs = month_range("2024-12", "2025-05")
    training_rows = []
    for cutoff in train_cutoffs:
        X, y, at_risk = window_features(tensor, months, cutoff)
        train_X_parts.append(X[at_risk])
        train_y_parts.append(y[at_risk])
        training_rows.append({"cutoff": cutoff, "at_risk": int(at_risk.sum()),
                              "inactive": int(y[at_risk].sum())})
    train_X = np.vstack(train_X_parts)
    train_y = np.concatenate(train_y_parts)
    maintenance_model = fit_ridge_logistic(train_X, train_y, args.ridge)

    test_X, test_y, test_at_risk = window_features(tensor, months, "2025_11")
    evaluation = cohort.loc[test_at_risk].copy().reset_index(drop=True)
    evaluation["future_inactive_6m"] = test_y[test_at_risk]
    evaluation["maintenance_hazard"] = ridge_predict(maintenance_model, test_X[test_at_risk])
    evaluation = add_controls(evaluation, args.advisories)

    controls = ["log_downloads", "log_stars", "age_years", "log_prior_advisories",
                "prior_max_cvss"]
    X_raw, _ = standardize_design(evaluation, ["maintenance_hazard"])
    X_adjusted, _ = standardize_design(evaluation, controls + ["maintenance_hazard"])
    y = evaluation["future_inactive_6m"].to_numpy(float)
    raw_model = fit_logistic(X_raw, y)
    adjusted_model = fit_logistic(X_adjusted, y)
    raw_effect = coefficient_row(raw_model, -1, "unadjusted_logistic", "future_inactive_6m")
    adjusted_effect = coefficient_row(
        adjusted_model, -1, "five_control_adjusted_logistic", "future_inactive_6m"
    )
    effects = pd.DataFrame([raw_effect, adjusted_effect])
    coefficient_details = complete_coefficient_table(
        adjusted_model, [*controls, "maintenance_hazard"]
    )
    correlations = correlation_table(
        evaluation, "future_inactive_6m", ["maintenance_hazard", *controls]
    )
    ols_predictors = ["maintenance_hazard", *controls]
    ols_table, ols_diagnostics = fit_ordinary_least_squares(
        evaluation, "future_inactive_6m", ols_predictors
    )
    performance = pd.DataFrame([
        {"model": "maintenance_hazard_raw", "n": len(y), "inactive": int(y.sum()),
         "base_rate": float(y.mean()), "roc_auc": auc(y, evaluation["maintenance_hazard"].to_numpy()),
         "average_precision": average_precision(y, evaluation["maintenance_hazard"].to_numpy())},
        {"model": "five_controls_plus_maintenance_hazard", "n": len(y), "inactive": int(y.sum()),
         "base_rate": float(y.mean()), "roc_auc": auc(y, adjusted_model["pred"]),
         "average_precision": average_precision(y, adjusted_model["pred"])},
    ])

    metadata = {
        "unit": "unique GitHub repository represented by its most-downloaded crate",
        "package_filter": str(args.packages) if args.packages else None,
        "filter_diagnostics": filter_diagnostics,
        "training_cutoffs": train_cutoffs,
        "training_windows": training_rows,
        "test_history": ["2023_12", "2025_11"],
        "test_outcome": ["2025_12", "2026_05"],
        "history_months": 24,
        "outcome_months": 6,
        "at_risk_rule": "at least one core maintenance event in the final six history months",
        "inactivity_rule": f"zero activity across all six future months for {CORE_ACTIVITY}",
        "features": FEATURE_NAMES,
        "controls": controls,
        "repositories_with_score_and_github": int(len(cohort)),
        "evaluation_repositories": int(len(evaluation)),
        "future_inactive": int(y.sum()),
        "future_inactive_rate": float(y.mean()),
        "model_converged": maintenance_model["converged"],
        "snapshot_caution": "Downloads and stars are static available snapshots; historical values were unavailable.",
    }

    evaluation.to_csv(args.output_dir / "repository_level_outcomes.csv", index=False)
    effects.to_csv(args.output_dir / "maintenance_inactivity_effects.csv", index=False)
    coefficient_details.to_csv(args.output_dir / "adjusted_coefficient_details.csv", index=False)
    correlations.to_csv(args.output_dir / "outcome_correlations.csv", index=False)
    ols_table.to_csv(args.output_dir / "traditional_ols_coefficient_table.csv", index=False)
    with (args.output_dir / "traditional_ols_model_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(ols_diagnostics, handle, indent=2)
    performance.to_csv(args.output_dir / "maintenance_inactivity_performance.csv", index=False)
    pd.DataFrame(training_rows).to_csv(args.output_dir / "training_window_diagnostics.csv", index=False)
    pd.DataFrame({"feature": ["intercept", *FEATURE_NAMES],
                  "coefficient": maintenance_model["beta"]}).to_csv(
        args.output_dir / "maintenance_model_coefficients.csv", index=False
    )
    with (args.output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(json.dumps(metadata, indent=2))
    print("\nEffects per 1 SD increase in maintenance hazard:")
    print(effects.to_string(index=False))
    print("\nPerformance:")
    print(performance.to_string(index=False))
    print("\nComplete adjusted model:")
    print(coefficient_details.to_string(index=False))
    print("\nCorrelations with future inactivity:")
    print(correlations.to_string(index=False))
    print("\nTraditional OLS linear-probability model:")
    print(ols_table.to_string(index=False))
    print("\nOLS model summary:")
    print(json.dumps(ols_diagnostics, indent=2))
    print(f"\nSaved results to {args.output_dir}")


if __name__ == "__main__":
    main()
