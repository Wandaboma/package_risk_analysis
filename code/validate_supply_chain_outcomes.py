#!/usr/bin/env python3
"""Validate crate criticality against ecosystem-oriented outcomes.

The analysis uses a prospective cutoff and evaluates two outcomes beyond CVSS:
1. occurrence/count of future advisories; and
2. time from advisory publication to the first patched release (right-censored).

Models adjust for available attention and maturity proxies: 90-day downloads,
GitHub stars, crate age, prior advisory history, last-release age, and in-degree.
Age, advisory history, and release age are frozen at the cutoff; the supplied
score, download, star, and graph columns are static snapshots and are flagged
as a temporal-validity limitation.
The script intentionally uses only scipy/numpy/pandas so it runs in the project
environment without additional statistical packages.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln
from scipy.stats import chi2, f as f_distribution, norm, pearsonr, rankdata, spearmanr
from scipy.stats import t as t_distribution

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
RESULT = BASE / "result"
SEVERITY = {"LOW": 1, "MODERATE": 2, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", default="2025-10-01T00:00:00Z")
    parser.add_argument("--observation-end", default=None,
                        help="Default: latest advisory publication timestamp in the input.")
    parser.add_argument("--scores", type=Path, default=RESULT / "crate_combined_criticality.csv")
    parser.add_argument("--packages", type=Path, default=None,
                        help="Optional CSV defining the cohort; expects package or crate_name.")
    parser.add_argument("--complete-controls", action="store_true",
                        help="Require observed downloads, stars, and creation date instead of imputing controls.")
    parser.add_argument("--importance", type=Path, default=RESULT / "all_crates_importance_processed.csv")
    parser.add_argument("--advisories", type=Path,
                        default=DATA / "github_crate_vulnerabilities_20260320_152944.csv")
    parser.add_argument("--crates", type=Path, default=DATA / "crates.csv")
    parser.add_argument("--stars", type=Path, default=DATA / "crates_with_stars.csv")
    parser.add_argument("--versions", type=Path, default=DATA / "versions.csv")
    parser.add_argument("--skip-patch", action="store_true",
                        help="Skip patched-release analysis (for advisory sources without patch fields).")
    parser.add_argument("--output-dir", type=Path,
                        default=RESULT / "supply_chain_outcome_validation")
    return parser.parse_args()


def utc(value: str | pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def clean_name(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.lower()


def numeric_frame(path: Path, usecols: Iterable[str]) -> pd.DataFrame:
    return pd.read_csv(path, usecols=list(usecols), low_memory=False)


def load_advisories(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".jsonl":
        frame = pd.read_json(path, lines=True)
    else:
        frame = pd.read_csv(path, low_memory=False)
    if "package_name" not in frame and "package" in frame:
        frame = frame.rename(columns={"package": "package_name"})
    if "firstPatchedVersion" not in frame:
        frame["firstPatchedVersion"] = pd.NA
    required = {"ghsaId", "package_name", "publishedAt", "severity", "firstPatchedVersion"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Advisory input missing columns: {sorted(missing)}")
    frame["crate_name"] = clean_name(frame["package_name"])
    frame["published_at"] = pd.to_datetime(frame["publishedAt"], errors="coerce", utc=True)
    frame["severity_numeric"] = (
        frame["severity"].astype(str).str.upper().map(SEVERITY).fillna(0).astype(int)
    )
    frame["patched_version"] = frame["firstPatchedVersion"].astype("string").str.strip()
    frame.loc[frame["patched_version"].isin(["", "nan", "None"]), "patched_version"] = pd.NA
    return frame.dropna(subset=["published_at", "crate_name"])


def load_cohort(args: argparse.Namespace, cutoff: pd.Timestamp, advisories: pd.DataFrame) -> pd.DataFrame:
    scores = pd.read_csv(args.scores, low_memory=False)
    if "crate_name" not in scores and "package" in scores:
        scores = scores.rename(columns={"package": "crate_name"})
    if "combined_score" not in scores and "combined_metric" in scores:
        scores = scores.rename(columns={"combined_metric": "combined_score"})
    required_score_columns = {"crate_name", "combined_score"}
    missing_score_columns = required_score_columns - set(scores.columns)
    if missing_score_columns:
        raise ValueError(f"Score input missing columns: {sorted(missing_score_columns)}")
    scores = scores[["crate_name", "combined_score"]].copy()
    scores["crate_name"] = clean_name(scores["crate_name"])
    if args.packages is not None:
        package_frame = pd.read_csv(args.packages, low_memory=False)
        package_column = "package" if "package" in package_frame else "crate_name"
        if package_column not in package_frame:
            raise ValueError("Package filter requires a package or crate_name column")
        requested = set(clean_name(package_frame[package_column]))
        scores = scores[scores["crate_name"].isin(requested)].copy()
        missing = requested - set(scores["crate_name"])
        if missing:
            print(f"Warning: {len(missing)} filtered packages lack a combined score.")

    importance = numeric_frame(
        args.importance, ["crate_name", "downloads_window", "in_degree_wcc"]
    )
    importance["crate_name"] = clean_name(importance["crate_name"])

    crates = numeric_frame(args.crates, ["name", "created_at"])
    crates["crate_name"] = clean_name(crates["name"])
    crates["created_at"] = pd.to_datetime(crates["created_at"], errors="coerce", utc=True)
    crates = crates[["crate_name", "created_at"]].drop_duplicates("crate_name")

    stars = numeric_frame(args.stars, ["name", "github_stars"])
    stars["crate_name"] = clean_name(stars["name"])
    stars["github_stars"] = pd.to_numeric(stars["github_stars"], errors="coerce")
    stars = stars.groupby("crate_name", as_index=False)["github_stars"].max()

    cohort = scores.merge(importance, on="crate_name", how="left")
    cohort = cohort.merge(crates, on="crate_name", how="left").merge(stars, on="crate_name", how="left")
    cohort = cohort[cohort["created_at"].isna() | cohort["created_at"].le(cutoff)].copy()
    if args.complete_controls:
        cohort = cohort.dropna(subset=["downloads_window", "github_stars", "created_at"]).copy()

    prior = advisories[advisories["published_at"].lt(cutoff)]
    prior_agg = prior.groupby("crate_name").agg(
        prior_advisory_count=("ghsaId", "nunique"),
        prior_max_severity=("severity_numeric", "max"),
    ).reset_index()
    cohort = cohort.merge(prior_agg, on="crate_name", how="left")

    cohort["age_years"] = (cutoff - cohort["created_at"]).dt.total_seconds() / 86400 / 365.25
    cohort["age_missing"] = cohort["age_years"].isna().astype(float)
    cohort["age_years"] = cohort["age_years"].fillna(cohort["age_years"].median()).clip(lower=0)
    cohort["log_downloads"] = np.log1p(pd.to_numeric(cohort["downloads_window"], errors="coerce").fillna(0).clip(lower=0))
    cohort["stars_missing"] = cohort["github_stars"].isna().astype(float)
    cohort["log_stars"] = np.log1p(cohort["github_stars"].fillna(0).clip(lower=0))
    cohort["log_in_degree"] = np.log1p(pd.to_numeric(cohort["in_degree_wcc"], errors="coerce").fillna(0).clip(lower=0))
    cohort["log_prior_advisories"] = np.log1p(cohort["prior_advisory_count"].fillna(0))
    cohort["prior_max_severity"] = cohort["prior_max_severity"].fillna(0)
    return cohort


def add_last_release_age(cohort: pd.DataFrame, versions_path: Path, cutoff: pd.Timestamp) -> pd.DataFrame:
    # Resolve crate IDs without loading large text columns, then stream version dates.
    crates = numeric_frame(DATA / "crates.csv", ["id", "name"])
    crates["crate_name"] = clean_name(crates["name"])
    target = crates[crates["crate_name"].isin(set(cohort["crate_name"]))][["id", "crate_name"]]
    id_to_name = dict(zip(target["id"], target["crate_name"]))
    wanted = set(id_to_name)
    latest: dict[int, pd.Timestamp] = {}
    for chunk in pd.read_csv(versions_path, usecols=["crate_id", "created_at"], chunksize=500_000):
        chunk = chunk[chunk["crate_id"].isin(wanted)].copy()
        if chunk.empty:
            continue
        chunk["created_at"] = pd.to_datetime(chunk["created_at"], errors="coerce", utc=True)
        chunk = chunk[chunk["created_at"].le(cutoff)]
        values = chunk.groupby("crate_id")["created_at"].max()
        for crate_id, value in values.items():
            if pd.notna(value) and (crate_id not in latest or value > latest[crate_id]):
                latest[int(crate_id)] = value
    release = pd.DataFrame({
        "crate_name": [id_to_name[i] for i in latest],
        "last_release_at": list(latest.values()),
    })
    cohort = cohort.merge(release, on="crate_name", how="left")
    cohort["release_age_missing"] = cohort["last_release_at"].isna().astype(float)
    cohort["last_release_age_years"] = (
        (cutoff - cohort["last_release_at"]).dt.total_seconds() / 86400 / 365.25
    )
    cohort["last_release_age_years"] = cohort["last_release_age_years"].fillna(
        cohort["last_release_age_years"].median()
    ).clip(lower=0)
    return cohort


def add_future_outcomes(cohort: pd.DataFrame, advisories: pd.DataFrame,
                        cutoff: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    future = advisories[advisories["published_at"].ge(cutoff) & advisories["published_at"].le(end)].copy()
    # A GHSA can have several patched-version rows; count it once per package.
    unique = future.drop_duplicates(["crate_name", "ghsaId"])
    agg = unique.groupby("crate_name").agg(
        future_advisory_count=("ghsaId", "nunique"),
        future_high_critical_count=("severity_numeric", lambda x: int((x >= 3).sum())),
    ).reset_index()
    cohort = cohort.merge(agg, on="crate_name", how="left")
    for column in ["future_advisory_count", "future_high_critical_count"]:
        cohort[column] = cohort[column].fillna(0).astype(int)
    cohort["has_future_advisory"] = (cohort["future_advisory_count"] > 0).astype(int)
    cohort["has_future_high_critical"] = (cohort["future_high_critical_count"] > 0).astype(int)
    return cohort, future


def standardize_design(frame: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    parts = [np.ones(len(frame))]
    scaling: dict[str, tuple[float, float]] = {}
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
        values = np.nan_to_num(values, nan=float(np.nanmedian(values)))
        mean, std = float(values.mean()), float(values.std())
        if std < 1e-12:
            std = 1.0
        parts.append((values - mean) / std)
        scaling[column] = (mean, std)
    return np.column_stack(parts), scaling


def fit_logistic(X: np.ndarray, y: np.ndarray) -> dict:
    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(X @ beta, -35, 35)
        p = expit(eta)
        loss = float(np.logaddexp(0, eta).sum() - y @ eta)
        return loss, X.T @ (p - y)
    result = minimize(lambda b: objective(b), np.zeros(X.shape[1]), jac=True, method="BFGS")
    beta = result.x
    p = expit(np.clip(X @ beta, -35, 35))
    hessian = X.T @ (X * (p * (1 - p))[:, None])
    covariance = np.linalg.pinv(hessian)
    return {"beta": beta, "se": np.sqrt(np.maximum(np.diag(covariance), 0)),
            "pred": p, "loglik": -objective(beta)[0], "converged": bool(result.success)}


def fit_poisson(X: np.ndarray, y: np.ndarray) -> dict:
    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(X @ beta, -20, 20)
        mu = np.exp(eta)
        nll = float((mu - y * eta + gammaln(y + 1)).sum())
        return nll, X.T @ (mu - y)
    result = minimize(lambda b: objective(b), np.zeros(X.shape[1]), jac=True, method="BFGS")
    beta = result.x
    mu = np.exp(np.clip(X @ beta, -20, 20))
    bread = np.linalg.pinv(X.T @ (X * mu[:, None]))
    scores = X * (y - mu)[:, None]
    robust = bread @ (scores.T @ scores) @ bread
    return {"beta": beta, "se": np.sqrt(np.maximum(np.diag(robust), 0)),
            "pred": mu, "loglik": -objective(beta)[0], "converged": bool(result.success)}


def auc(y: np.ndarray, score: np.ndarray) -> float:
    pos, neg = y.sum(), len(y) - y.sum()
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata(score, method="average")
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    ordered = y[order]
    return float((np.cumsum(ordered) / np.arange(1, len(y) + 1) * ordered).sum() / ordered.sum())


def coefficient_row(model: dict, index: int, model_name: str, outcome: str,
                    effect: str = "odds_ratio") -> dict:
    beta, se = float(model["beta"][index]), float(model["se"][index])
    return {
        "outcome": outcome, "model": model_name, "effect_type": effect,
        "estimate_per_1sd": float(np.exp(beta)),
        "ci_low": float(np.exp(beta - 1.96 * se)),
        "ci_high": float(np.exp(beta + 1.96 * se)),
        "p_value": float(2 * norm.sf(abs(beta / se))) if se > 0 else float("nan"),
        "coefficient": beta, "std_error": se, "converged": model["converged"],
    }


def fit_prospective_models(cohort: pd.DataFrame, controls: list[str],
                           specification: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    X0, _ = standardize_design(cohort, controls)
    X1, _ = standardize_design(cohort, controls + ["combined_score"])
    rows, performance = [], []
    for outcome in ["has_future_advisory", "has_future_high_critical"]:
        y = cohort[outcome].to_numpy(float)
        base, adjusted = fit_logistic(X0, y), fit_logistic(X1, y)
        row = coefficient_row(adjusted, -1, f"{specification}_adjusted_logistic", outcome)
        row["likelihood_ratio_p"] = float(chi2.sf(2 * (adjusted["loglik"] - base["loglik"]), 1))
        rows.append(row)
        raw_score = cohort["combined_score"].to_numpy(float)
        performance.append({"outcome": outcome, "model": "raw_score_directional", "n": len(y),
                    "events": int(y.sum()), "roc_auc": auc(y, raw_score),
                    "average_precision": average_precision(y, raw_score),
                    "log_likelihood": np.nan})
        for name, model in [(f"{specification}_controls_only", base),
                    (f"{specification}_controls_plus_score", adjusted)]:
            performance.append({"outcome": outcome, "model": name, "n": len(y),
                                "events": int(y.sum()), "roc_auc": auc(y, model["pred"]),
                                "average_precision": average_precision(y, model["pred"]),
                                "log_likelihood": model["loglik"]})
    y_count = cohort["future_advisory_count"].to_numpy(float)
    count_model = fit_poisson(X1, y_count)
    rows.append(coefficient_row(count_model, -1, f"{specification}_adjusted_poisson_robust",
                                "future_advisory_count", "incidence_rate_ratio"))
    return pd.DataFrame(rows), pd.DataFrame(performance)


def full_ratio_table(model: dict, predictors: list[str], outcome: str,
                     model_name: str, effect_type: str) -> pd.DataFrame:
    rows = []
    for index, predictor in enumerate(["intercept", *predictors]):
        beta, se = float(model["beta"][index]), float(model["se"][index])
        rows.append({
            "outcome": outcome, "model": model_name, "predictor": predictor,
            "coefficient": beta, "std_error": se,
            "z_value": beta / se if se > 0 else np.nan,
            "p_value": float(2 * norm.sf(abs(beta / se))) if se > 0 else np.nan,
            "effect_type": effect_type, "ratio_estimate": float(np.exp(beta)),
            "ratio_ci_low": float(np.exp(beta - 1.96 * se)),
            "ratio_ci_high": float(np.exp(beta + 1.96 * se)),
            "standardization": "none" if predictor == "intercept" else "per 1 SD increase",
        })
    return pd.DataFrame(rows)


def fit_traditional_ols(frame: pd.DataFrame, outcome: str,
                        predictors: list[str]) -> tuple[pd.DataFrame, dict]:
    raw = frame[predictors].to_numpy(float)
    means, scales = raw.mean(axis=0), raw.std(axis=0)
    scales[scales < 1e-12] = 1.0
    X = np.column_stack([np.ones(len(frame)), (raw - means) / scales])
    y = frame[outcome].to_numpy(float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    residuals = y - X @ beta
    n, p = X.shape
    df_resid = n - p
    rss = float(residuals @ residuals)
    tss = float(np.square(y - y.mean()).sum())
    variance = rss / df_resid
    se = np.sqrt(np.maximum(np.diag(variance * np.linalg.pinv(X.T @ X)), 0))
    t_values = beta / se
    critical = float(t_distribution.ppf(0.975, df_resid))
    table = pd.DataFrame({
        "predictor": ["intercept", *predictors], "coefficient": beta,
        "std_error": se, "t_value": t_values,
        "p_value": 2 * t_distribution.sf(np.abs(t_values), df_resid),
        "ci_low": beta - critical * se, "ci_high": beta + critical * se,
        "standardization": ["none", *(["per 1 SD increase"] * len(predictors))],
    })
    r_squared = 1 - rss / tss
    k = p - 1
    f_statistic = ((tss - rss) / k) / (rss / df_resid)
    summary = {
        "outcome": outcome, "observations": n, "predictors": k,
        "residual_df": df_resid, "r_squared": r_squared,
        "adjusted_r_squared": 1 - (1 - r_squared) * (n - 1) / df_resid,
        "f_statistic": f_statistic,
        "f_p_value": float(f_distribution.sf(f_statistic, k, df_resid)),
        "residual_standard_error": float(np.sqrt(variance)),
    }
    return table, summary


def run_full_tables(cohort: pd.DataFrame, controls: list[str], output_dir: Path) -> None:
    predictors = ["combined_score", *controls]
    X, _ = standardize_design(cohort, predictors)
    all_tables = []
    for outcome in ["has_future_advisory", "has_future_high_critical"]:
        model = fit_logistic(X, cohort[outcome].to_numpy(float))
        all_tables.append(full_ratio_table(
            model, predictors, outcome, "adjusted_logistic", "odds_ratio"
        ))
    poisson = fit_poisson(X, cohort["future_advisory_count"].to_numpy(float))
    all_tables.append(full_ratio_table(
        poisson, predictors, "future_advisory_count", "robust_poisson",
        "incidence_rate_ratio"
    ))
    pd.concat(all_tables, ignore_index=True).to_csv(
        output_dir / "full_adjusted_regression_tables.csv", index=False
    )

    correlations = []
    for predictor in predictors:
        x, y = cohort[predictor], cohort["future_advisory_count"]
        pearson_r, pearson_p = pearsonr(x, y)
        rho, rho_p = spearmanr(x, y)
        correlations.append({"predictor": predictor, "pearson_r": pearson_r,
                             "pearson_p": pearson_p, "spearman_rho": rho,
                             "spearman_p": rho_p})
    pd.DataFrame(correlations).to_csv(output_dir / "advisory_count_correlations.csv", index=False)

    ols_table, ols_summary = fit_traditional_ols(
        cohort, "future_advisory_count", predictors
    )
    ols_table.to_csv(output_dir / "traditional_ols_advisory_count.csv", index=False)
    with (output_dir / "traditional_ols_advisory_count_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(ols_summary, handle, indent=2)


def build_patch_outcome(future: pd.DataFrame, cohort: pd.DataFrame, versions_path: Path,
                        end: pd.Timestamp) -> pd.DataFrame:
    # Select the first future GHSA for each crate, retaining all candidate patched versions.
    first = (future[["crate_name", "ghsaId", "published_at"]]
             .drop_duplicates().sort_values("published_at").groupby("crate_name", as_index=False).first())
    candidates = future.merge(first, on=["crate_name", "ghsaId", "published_at"], how="inner")
    with_patch = candidates.dropna(subset=["patched_version"])
    wanted_pairs = set(zip(with_patch["crate_name"], with_patch["patched_version"].astype(str)))
    target_names = {name for name, _ in wanted_pairs}

    crates = numeric_frame(DATA / "crates.csv", ["id", "name"])
    crates["crate_name"] = clean_name(crates["name"])
    id_to_name = dict(zip(crates["id"], crates["crate_name"]))
    target_ids = {crate_id for crate_id, name in id_to_name.items() if name in target_names}
    releases: dict[tuple[str, str], pd.Timestamp] = {}
    for chunk in pd.read_csv(versions_path, usecols=["crate_id", "num", "created_at"], chunksize=500_000):
        chunk = chunk[chunk["crate_id"].isin(target_ids)].copy()
        if chunk.empty:
            continue
        chunk["crate_name"] = chunk["crate_id"].map(id_to_name)
        chunk["num"] = chunk["num"].astype(str).str.strip()
        chunk = chunk[[pair in wanted_pairs for pair in zip(chunk["crate_name"], chunk["num"])]].copy()
        chunk["created_at"] = pd.to_datetime(chunk["created_at"], errors="coerce", utc=True)
        for row in chunk.itertuples(index=False):
            key = (row.crate_name, row.num)
            if pd.notna(row.created_at) and (key not in releases or row.created_at < releases[key]):
                releases[key] = row.created_at

    candidates["patch_release_at"] = [
        releases.get((name, str(version))) if pd.notna(version) else pd.NaT
        for name, version in zip(candidates["crate_name"], candidates["patched_version"])
    ]
    patch = candidates.groupby("crate_name", as_index=False).agg(
        ghsaId=("ghsaId", "first"), published_at=("published_at", "first"),
        patch_release_at=("patch_release_at", "min"),
        patch_version_recorded=("patched_version", lambda x: int(x.notna().any())),
    )
    patch["patch_observed"] = patch["patch_release_at"].notna().astype(int)
    raw_delay = (patch["patch_release_at"] - patch["published_at"]).dt.total_seconds() / 86400
    patch["predisclosure_patch"] = (raw_delay < 0).fillna(False).astype(int)
    patch["time_days"] = np.where(
        patch["patch_observed"].eq(1), np.maximum(raw_delay, 0.5),
        np.maximum((end - patch["published_at"]).dt.total_seconds() / 86400, 0.5),
    )
    return cohort.merge(patch, on="crate_name", how="inner")


def cox_objective(beta: np.ndarray, X: np.ndarray, times: np.ndarray,
                  events: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    eta = np.clip(X @ beta, -30, 30)
    weights = np.exp(eta)
    loglik = 0.0
    gradient = np.zeros(X.shape[1])
    information = np.zeros((X.shape[1], X.shape[1]))
    for time in np.unique(times[events == 1]):
        deaths = (times == time) & (events == 1)
        risk = times >= time
        d = int(deaths.sum())
        rw = weights[risk]
        rx = X[risk]
        s0 = rw.sum()
        s1 = (rx * rw[:, None]).sum(axis=0)
        s2 = np.einsum("i,ij,ik->jk", rw, rx, rx)
        loglik += eta[deaths].sum() - d * np.log(s0)
        gradient += X[deaths].sum(axis=0) - d * s1 / s0
        information += d * (s2 / s0 - np.outer(s1 / s0, s1 / s0))
    return -float(loglik), -gradient, information


def fit_cox(X: np.ndarray, times: np.ndarray, events: np.ndarray) -> dict:
    result = minimize(lambda b: cox_objective(b, X, times, events)[:2],
                      np.zeros(X.shape[1]), jac=True, method="BFGS")
    _, _, information = cox_objective(result.x, X, times, events)
    covariance = np.linalg.pinv(information)
    return {"beta": result.x, "se": np.sqrt(np.maximum(np.diag(covariance), 0)),
            "converged": bool(result.success)}


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cutoff = utc(args.cutoff)
    advisories = load_advisories(args.advisories)
    end = utc(args.observation_end) if args.observation_end else advisories["published_at"].max()
    if end <= cutoff:
        raise ValueError("Observation end must be later than cutoff")

    cohort = load_cohort(args, cutoff, advisories)
    if not args.skip_patch:
        cohort = add_last_release_age(cohort, args.versions, cutoff)
    cohort, future = add_future_outcomes(cohort, advisories, cutoff, end)

    core_controls = ["log_downloads", "log_stars", "age_years", "log_prior_advisories"]
    effects, performance = fit_prospective_models(cohort, core_controls, "four_control")
    run_full_tables(cohort, core_controls, args.output_dir)

    patch = pd.DataFrame()
    if not args.skip_patch:
        patch = build_patch_outcome(future, cohort, args.versions, end)
        cox_columns = core_controls + ["combined_score"]
        X_cox, _ = standardize_design(patch, cox_columns)
        # Cox models have no intercept.
        cox = fit_cox(X_cox[:, 1:], patch["time_days"].to_numpy(float),
                      patch["patch_observed"].to_numpy(int))
        cox_row = coefficient_row(
            cox, -1, "core_adjusted_cox_breslow_exploratory",
            "time_to_patched_release", "hazard_ratio"
        )
        effects = pd.concat([effects, pd.DataFrame([cox_row])], ignore_index=True)

    rho, rho_p = spearmanr(cohort["combined_score"], cohort["future_advisory_count"])
    count_mean = float(cohort["future_advisory_count"].mean())
    count_variance = float(cohort["future_advisory_count"].var(ddof=1))
    summary = {
        "design": {"cutoff": cutoff.isoformat(), "observation_end": end.isoformat(),
                   "follow_up_days": float((end - cutoff).total_seconds() / 86400),
                   "controls": core_controls,
                   "complete_control_cases": bool(args.complete_controls),
                   "snapshot_caution": "The score, downloads, stars, and graph controls are static snapshots; interpret this as temporally split association unless those inputs are reconstructed at the cutoff."},
        "cohort": {"crates": int(len(cohort)),
                   "package_filter": str(args.packages) if args.packages else None,
                   "future_advisory_crates": int(cohort["has_future_advisory"].sum()),
                   "future_high_critical_crates": int(cohort["has_future_high_critical"].sum()),
                   "future_unique_advisories": int(cohort["future_advisory_count"].sum()),
                   "base_rate": float(cohort["has_future_advisory"].mean())},
        "count_association": {"spearman_rho": float(rho), "p_value": float(rho_p),
                      "mean": count_mean, "variance": count_variance,
                      "variance_to_mean_ratio": count_variance / count_mean if count_mean > 0 else None,
                      "count_model": "Poisson with sandwich-robust standard errors"},
        "patch_cohort": None if args.skip_patch else {
            "crates_with_future_advisory": int(len(patch)),
            "with_recorded_patch_version": int(patch["patch_version_recorded"].sum()),
            "matched_patched_releases": int(patch["patch_observed"].sum()),
            "right_censored": int((1 - patch["patch_observed"]).sum()),
            "patched_before_disclosure": int(patch["predisclosure_patch"].sum()),
            "median_observed_delay_days": float(
                patch.loc[patch["patch_observed"].eq(1), "time_days"].median()
            )},
    }

    effects.to_csv(args.output_dir / "adjusted_effects.csv", index=False)
    performance.to_csv(args.output_dir / "predictive_performance.csv", index=False)
    cohort.to_csv(args.output_dir / "crate_level_outcomes.csv", index=False)
    if not patch.empty:
        patch.to_csv(args.output_dir / "patch_time_cohort.csv", index=False)
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))
    print("\nAdjusted score effects (per 1 SD):")
    print(effects.to_string(index=False))
    print("\nPredictive performance:")
    print(performance.to_string(index=False))
    print(f"\nSaved results to {args.output_dir}")


if __name__ == "__main__":
    main()
