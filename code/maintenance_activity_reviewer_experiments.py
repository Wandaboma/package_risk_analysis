#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reviewer-focused maintenance activity experiments on the GH Archive monthly-new data.

This script keeps the temporal setting from advanced_maintenance_prediction.py:
20 months of activity are used as input and the next 4 months define the future
activity label. It adds the reviewer-requested checks around maintenance labels:

* compare the original "any future activity" label with stricter maintainer-side
  labels;
* compare original maintenance features with role-aware and maintainer-focused
  feature sets;
* optionally rerun the same 20+4 workflow over every available sliding window;
* save test metrics, label diagnostics, and logistic feature importances.

The Mamba classifier is available when PyTorch is installed. A pure NumPy
logistic probe is also included so the label/feature ablations remain runnable
in a minimal environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


RANDOM_STATE = 42
TRAIN_MONTHS = 20
LABEL_MONTHS = 4
TOTAL_MONTHS = TRAIN_MONTHS + LABEL_MONTHS

BASE_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = BASE_DIR.parent
DATA_DIR = EXPERIMENT_DIR / "data"
DEFAULT_MONTHLY_DIR = DATA_DIR / "monthly-new" / "monthly"
DEFAULT_CRATES_CSV = DATA_DIR / "crates.csv"
DEFAULT_RESULT_DIR = EXPERIMENT_DIR / "result"


ORIGINAL_FEATURES = [
    "push_events",
    "issues_opened",
    "issues_closed",
    "prs_opened",
    "prs_closed",
    "prs_merged",
    "issue_comments",
    "pr_review_comments",
    "releases_published",
    "watch_started",
    "active_contributors_count",
    "days_since_last_release",
]

ROLE_AWARE_FEATURES = ORIGINAL_FEATURES + [
    "active_days",
    "contributor_days",
    "push_commits",
    "push_distinct_commits",
    "issues_reopened",
    "issue_only_comments",
    "pr_conversation_comments",
    "issue_resolution_count",
    "issue_resolution_days_mean",
    "pr_reviews_submitted",
    "pr_reviews_approved",
    "pr_reviews_changes_requested",
    "pr_close_days_mean",
    "pr_merge_days_mean",
    "forks",
    "branches_created",
    "branches_deleted",
    "tags_created",
    "tags_deleted",
    "code_contributors_count",
    "maintainer_contributors_count",
    "external_contributors_count",
    "unknown_role_contributors_count",
    "maintainer_issue_comments",
    "external_issue_comments",
    "unknown_role_issue_comments",
    "maintainer_pr_reviews",
    "external_pr_reviews",
    "maintainer_pr_review_comments",
    "external_pr_review_comments",
]

MAINTAINER_FOCUSED_FEATURES = [
    "push_events",
    "push_commits",
    "push_distinct_commits",
    "issues_closed",
    "prs_closed",
    "prs_merged",
    "pr_reviews_approved",
    "pr_reviews_changes_requested",
    "releases_published",
    "active_days",
    "contributor_days",
    "code_contributors_count",
    "maintainer_contributors_count",
    "maintainer_issue_comments",
    "maintainer_pr_reviews",
    "maintainer_pr_review_comments",
    "issue_resolution_count",
    "issue_resolution_days_mean",
    "pr_close_days_mean",
    "pr_merge_days_mean",
    "days_since_last_release",
]

USER_SIDE_FEATURES = [
    "issues_opened",
    "issue_comments",
    "issue_only_comments",
    "pr_conversation_comments",
    "prs_opened",
    "watch_started",
    "forks",
    "external_contributors_count",
    "external_issue_comments",
    "external_pr_reviews",
    "external_pr_review_comments",
    "unknown_role_contributors_count",
    "unknown_role_issue_comments",
]

FEATURE_SETS = {
    "original": ORIGINAL_FEATURES,
    "role_aware": ROLE_AWARE_FEATURES,
    "maintainer_focused": MAINTAINER_FOCUSED_FEATURES,
    "user_side": USER_SIDE_FEATURES,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def month_from_filename(path: Path) -> str:
    return path.name.replace("delta_", "").replace(".json", "")


def list_month_files(monthly_dir: Path) -> list[Path]:
    files = sorted(monthly_dir.glob("delta_*.json"), key=month_from_filename)
    if not files:
        raise FileNotFoundError(f"No delta_*.json files found in {monthly_dir}")
    return files


def normalize_repo_url(repo_url: Any) -> str:
    if not isinstance(repo_url, str) or not repo_url.strip():
        return ""
    text = repo_url.strip().lower().strip("\"'")
    if text.startswith("github:"):
        owner_repo = text.split(":", 1)[1]
    elif "github.com/" in text:
        owner_repo = text.split("github.com/", 1)[1]
    else:
        return ""
    owner_repo = owner_repo.split("?", 1)[0].split("#", 1)[0].strip("/")
    if owner_repo.endswith(".git"):
        owner_repo = owner_repo[:-4]
    parts = [part for part in owner_repo.split("/") if part]
    if len(parts) < 2:
        return ""
    return f"github:{parts[0]}/{parts[1]}"


def load_repo_to_crate_name(crates_csv: Path) -> dict[str, str]:
    if not crates_csv.exists():
        return {}
    mapping: dict[str, str] = {}
    with crates_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            repo = normalize_repo_url(row.get("repository"))
            name = str(row.get("name") or "").strip()
            if repo and name and repo not in mapping:
                mapping[repo] = name
    return mapping


def load_monthly_activity(
    monthly_dir: Path,
    months: Optional[set[str]] = None,
    max_repos: Optional[int] = None,
) -> tuple[dict[str, dict[str, dict[str, Any]]], list[str], dict[str, Any]]:
    repo_timeseries: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    selected_files = [
        path for path in list_month_files(monthly_dir)
        if months is None or month_from_filename(path) in months
    ]
    selected_months: list[str] = []
    meta = {
        "monthly_dir": str(monthly_dir),
        "files_loaded": 0,
        "sparse_output": True,
        "note": "Missing repo-months are treated as zero activity.",
    }

    allowed_repos: Optional[set[str]] = None
    for path in selected_files:
        month = month_from_filename(path)
        selected_months.append(month)
        print(f"Loading {path.name} ...")
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        meta["files_loaded"] += 1
        if "_meta" in data:
            meta[f"{month}_meta"] = data["_meta"]

        for repo, activity in data.items():
            if not repo.startswith("github:") or not isinstance(activity, dict):
                continue
            if max_repos is not None:
                if allowed_repos is None:
                    allowed_repos = set()
                if repo not in allowed_repos and len(allowed_repos) >= max_repos:
                    continue
                allowed_repos.add(repo)
            repo_timeseries[repo][month] = activity

    return dict(repo_timeseries), sorted(selected_months), meta


def numeric(activity: dict[str, Any], key: str) -> float:
    value = activity.get(key, 0)
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        if math.isnan(value) if isinstance(value, float) else False:
            return 0.0
        return float(value)
    if isinstance(value, list):
        return float(len(value))
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def month_activity(repo_data: dict[str, dict[str, Any]], month: str) -> dict[str, Any]:
    # monthly-new is sparse by design; a missing repo-month means zero events.
    return repo_data.get(month, {})


def build_sequence_matrix(
    repo_timeseries: dict[str, dict[str, dict[str, Any]]],
    months: list[str],
    features: list[str],
    repos: Optional[list[str]] = None,
) -> tuple[np.ndarray, list[str]]:
    repo_names = repos or sorted(repo_timeseries)
    X = np.zeros((len(repo_names), len(months), len(features)), dtype=np.float32)
    for i, repo in enumerate(repo_names):
        repo_data = repo_timeseries.get(repo, {})
        for t, month in enumerate(months):
            activity = month_activity(repo_data, month)
            for j, feature in enumerate(features):
                X[i, t, j] = numeric(activity, feature)
    return X, repo_names


def has_any(activity: dict[str, Any], keys: Iterable[str]) -> bool:
    return any(numeric(activity, key) > 0 for key in keys)


def label_legacy_any(repo_data: dict[str, dict[str, Any]], future_months: list[str]) -> int:
    keys = [
        "push_events",
        "issues_opened",
        "prs_opened",
        "prs_merged",
        "active_contributors_count",
    ]
    return int(any(has_any(month_activity(repo_data, month), keys) for month in future_months))


def label_maintainer_response(repo_data: dict[str, dict[str, Any]], future_months: list[str]) -> int:
    # Stronger response signals suggested by the reviewers: commits/pushes,
    # releases, merged PRs, issue closure, and maintainer-side comments/reviews.
    keys = [
        "push_events",
        "push_commits",
        "releases_published",
        "prs_merged",
        "issues_closed",
        "maintainer_issue_comments",
        "maintainer_pr_reviews",
        "maintainer_pr_review_comments",
        "pr_reviews_approved",
        "pr_reviews_changes_requested",
    ]
    return int(any(has_any(month_activity(repo_data, month), keys) for month in future_months))


def label_maintainer_role_only(repo_data: dict[str, dict[str, Any]], future_months: list[str]) -> int:
    keys = [
        "maintainer_contributors_count",
        "maintainer_issue_comments",
        "maintainer_pr_reviews",
        "maintainer_pr_review_comments",
    ]
    return int(any(has_any(month_activity(repo_data, month), keys) for month in future_months))


def label_user_initiated(repo_data: dict[str, dict[str, Any]], future_months: list[str]) -> int:
    keys = [
        "issues_opened",
        "prs_opened",
        "external_issue_comments",
        "external_pr_reviews",
        "external_pr_review_comments",
        "watch_started",
        "forks",
    ]
    return int(any(has_any(month_activity(repo_data, month), keys) for month in future_months))


LABEL_SCHEMES: dict[str, Callable[[dict[str, dict[str, Any]], list[str]], int]] = {
    "legacy_any": label_legacy_any,
    "maintainer_response": label_maintainer_response,
    "maintainer_role_only": label_maintainer_role_only,
    "user_initiated": label_user_initiated,
}


def build_labels(
    repo_timeseries: dict[str, dict[str, dict[str, Any]]],
    repos: list[str],
    future_months: list[str],
    scheme: str,
) -> np.ndarray:
    labeler = LABEL_SCHEMES[scheme]
    return np.array([labeler(repo_timeseries.get(repo, {}), future_months) for repo in repos], dtype=np.int64)


def stratified_train_test_split(
    y: np.ndarray,
    test_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for label in np.unique(y):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_size))) if len(idx) > 1 else 0
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return np.array(train_idx, dtype=np.int64), np.array(test_idx, dtype=np.int64)


@dataclass
class MinMax:
    min_: np.ndarray
    scale_: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "MinMax":
        min_ = X.min(axis=0)
        max_ = X.max(axis=0)
        span = np.where(max_ > min_, max_ - min_, 1.0)
        return cls(min_=min_, scale_=span)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.min_) / self.scale_


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = y_true.astype(int)
    n_pos = int(y_true.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # Average ranks for tied scores.
    sorted_scores = scores[order]
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        if end - start > 1:
            avg = (start + 1 + end) / 2.0
            ranks[order[start:end]] = avg
        start = end
    rank_sum_pos = ranks[y_true == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = y_true.astype(int)
    total_pos = int(y_true.sum())
    if total_pos == 0:
        return float("nan")
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    precision = tp / (np.arange(len(y_sorted)) + 1)
    return float((precision * y_sorted).sum() / total_pos)


def classification_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) else 0.0
    return {
        "roc_auc": roc_auc(y_true, scores),
        "pr_auc": average_precision(y_true, scores),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def train_logistic_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    epochs: int,
    lr: float,
    l2: float,
) -> tuple[np.ndarray, np.ndarray]:
    Xtr = X_train.reshape(X_train.shape[0], -1)
    Xte = X_test.reshape(X_test.shape[0], -1)
    w = np.zeros(Xtr.shape[1], dtype=np.float64)
    b = 0.0
    y_float = y_train.astype(np.float64)
    for _ in range(epochs):
        scores = sigmoid(Xtr @ w + b)
        error = scores - y_float
        grad_w = (Xtr.T @ error) / len(y_train) + l2 * w
        grad_b = float(error.mean())
        w -= lr * grad_w
        b -= lr * grad_b
    return sigmoid(Xte @ w + b), w


if HAS_TORCH:

    class MambaBlock(nn.Module):
        def __init__(self, d_model: int, d_state: int = 16, dropout: float = 0.2):
            super().__init__()
            self.d_state = d_state
            self.in_proj = nn.Linear(d_model, d_model * 2)
            self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
            self.dt_proj = nn.Linear(d_model, d_model)
            self.A = nn.Parameter(torch.randn(d_model, d_state))
            self.B_proj = nn.Linear(d_model, d_state)
            self.C_proj = nn.Linear(d_model, d_state)
            self.D = nn.Parameter(torch.ones(d_model))
            self.out_proj = nn.Linear(d_model, d_model)
            self.norm = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            residual = x
            batch, length, d_model = x.shape
            x_in, gate = self.in_proj(x).chunk(2, dim=-1)
            x_conv = self.conv1d(x_in.transpose(1, 2)).transpose(1, 2)
            x_conv = nn.functional.silu(x_conv)
            dt = nn.functional.softplus(self.dt_proj(x_conv))
            b_input = self.B_proj(x_conv)
            c_input = self.C_proj(x_conv)
            a_neg = -torch.exp(self.A)
            h = torch.zeros(batch, d_model, self.d_state, device=x.device)
            outputs = []
            for t in range(length):
                dt_t = dt[:, t, :]
                d_a = torch.exp(dt_t.unsqueeze(-1) * a_neg.unsqueeze(0))
                d_b = dt_t.unsqueeze(-1) * b_input[:, t, :].unsqueeze(1)
                h = h * d_a + d_b * x_conv[:, t, :].unsqueeze(-1)
                y_t = (h * c_input[:, t, :].unsqueeze(1)).sum(dim=-1)
                outputs.append(y_t + self.D * x_conv[:, t, :])
            y = torch.stack(outputs, dim=1)
            y = self.out_proj(y * nn.functional.silu(gate))
            return self.dropout(self.norm(y + residual))


    class MambaModel(nn.Module):
        def __init__(self, n_features: int, d_model: int = 64, n_layers: int = 2, dropout: float = 0.3):
            super().__init__()
            self.input_proj = nn.Linear(n_features, d_model)
            self.layers = nn.ModuleList([MambaBlock(d_model, dropout=dropout) for _ in range(n_layers)])
            self.fc1 = nn.Linear(d_model, 32)
            self.dropout = nn.Dropout(dropout)
            self.fc2 = nn.Linear(32, 1)

        def forward(self, x):
            x = self.input_proj(x)
            for layer in self.layers:
                x = layer(x)
            x = x.mean(dim=1)
            x = torch.relu(self.fc1(x))
            x = self.dropout(x)
            return torch.sigmoid(self.fc2(x)).squeeze(-1)


def train_mamba(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    epochs: int,
    batch_size: int,
    seed: int,
) -> tuple[np.ndarray, Any]:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is not installed; use --model logistic or install torch.")
    set_seed(seed)
    train_idx, val_idx = stratified_train_test_split(y_train, test_size=0.2, seed=seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MambaModel(n_features=X_train.shape[2]).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6)

    train_ds = TensorDataset(
        torch.tensor(X_train[train_idx], dtype=torch.float32),
        torch.tensor(y_train[train_idx], dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(X_train[val_idx], dtype=torch.float32),
        torch.tensor(y_train[val_idx], dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    best_loss = float("inf")
    best_state = None
    patience = 10
    stale = 0
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_losses.append(float(criterion(model(xb), yb).item()) * xb.size(0))
        val_loss = sum(val_losses) / len(val_ds)
        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32))
    test_loader = DataLoader(test_ds, batch_size=batch_size)
    probs = []
    with torch.no_grad():
        for (xb,) in test_loader:
            probs.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(probs), model


def summarize_labels(
    repo_timeseries: dict[str, dict[str, dict[str, Any]]],
    repos: list[str],
    future_months: list[str],
) -> list[dict[str, Any]]:
    columns = {scheme: build_labels(repo_timeseries, repos, future_months, scheme) for scheme in LABEL_SCHEMES}
    rows = []
    for scheme, values in columns.items():
        rows.append({
            "scheme": scheme,
            "positive": int(values.sum()),
            "negative": int(len(values) - values.sum()),
            "positive_rate": float(values.mean()) if len(values) else 0.0,
        })
    legacy = columns["legacy_any"]
    for scheme, values in columns.items():
        if scheme == "legacy_any":
            continue
        rows.append({
            "scheme": f"legacy_overlap_with_{scheme}",
            "positive": int(((legacy == 1) & (values == 1)).sum()),
            "negative": int(((legacy == 1) & (values == 0)).sum()),
            "positive_rate": float(((legacy == 1) & (values == 1)).sum() / max(1, legacy.sum())),
        })
    return rows


def window_specs(months: list[str], mode: str, max_windows: Optional[int]) -> list[tuple[str, list[str], list[str]]]:
    if len(months) < TOTAL_MONTHS:
        raise ValueError(f"Need at least {TOTAL_MONTHS} months, found {len(months)}")
    starts = list(range(0, len(months) - TOTAL_MONTHS + 1))
    if mode == "latest":
        starts = [starts[-1]]
    if max_windows is not None:
        starts = starts[:max_windows]
    specs = []
    for start in starts:
        train = months[start:start + TRAIN_MONTHS]
        future = months[start + TRAIN_MONTHS:start + TOTAL_MONTHS]
        name = f"{train[0]}__{future[-1]}"
        specs.append((name, train, future))
    return specs


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def feature_importance_rows(
    weights: np.ndarray,
    features: list[str],
    sequence_length: int,
    context: dict[str, Any],
) -> list[dict[str, Any]]:
    if weights.size != sequence_length * len(features):
        return []
    matrix = np.abs(weights.reshape(sequence_length, len(features)))
    rows = []
    for idx, feature in enumerate(features):
        rows.append({
            **context,
            "feature": feature,
            "mean_abs_weight": float(matrix[:, idx].mean()),
            "max_abs_weight": float(matrix[:, idx].max()),
        })
    rows.sort(key=lambda row: row["mean_abs_weight"], reverse=True)
    return rows


def run_experiment(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or (DEFAULT_RESULT_DIR / f"maintenance_reviewer_experiments_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_month_files = list_month_files(args.monthly_dir)
    all_months = [month_from_filename(path) for path in all_month_files]
    specs = window_specs(all_months, args.windows, args.max_windows)
    months_needed = {month for _, train, future in specs for month in [*train, *future]}

    repo_timeseries, loaded_months, load_meta = load_monthly_activity(
        args.monthly_dir,
        months=months_needed,
        max_repos=args.max_repos,
    )
    repos = sorted(repo_timeseries)
    if args.crates_csv.exists():
        repo_to_crate = load_repo_to_crate_name(args.crates_csv)
    else:
        repo_to_crate = {}

    metrics_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []

    print(f"Loaded {len(repos):,} repositories and {len(loaded_months)} months.")
    for window_name, train_months, future_months in specs:
        print(f"\nWindow {window_name}: train {train_months[0]}..{train_months[-1]}, label {future_months[0]}..{future_months[-1]}")
        for row in summarize_labels(repo_timeseries, repos, future_months):
            label_rows.append({"window": window_name, **row})

        for label_scheme in args.label_schemes:
            y = build_labels(repo_timeseries, repos, future_months, label_scheme)
            if len(np.unique(y)) < 2:
                print(f"  Skipping {label_scheme}: only one class present.")
                continue
            train_idx, test_idx = stratified_train_test_split(y, test_size=args.test_size, seed=args.seed)

            for feature_set_name in args.feature_sets:
                features = FEATURE_SETS[feature_set_name]
                X, repo_names = build_sequence_matrix(repo_timeseries, train_months, features, repos=repos)
                n_train, seq_len, n_features = X[train_idx].shape
                scaler = MinMax.fit(X[train_idx].reshape(-1, n_features))
                X_scaled = scaler.transform(X.reshape(-1, n_features)).reshape(X.shape)

                model_name = args.model
                weights = None
                if model_name == "logistic":
                    scores, weights = train_logistic_probe(
                        X_scaled[train_idx],
                        y[train_idx],
                        X_scaled[test_idx],
                        epochs=args.epochs,
                        lr=args.learning_rate,
                        l2=args.l2,
                    )
                elif model_name == "mamba":
                    scores, model = train_mamba(
                        X_scaled[train_idx],
                        y[train_idx],
                        X_scaled[test_idx],
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        seed=args.seed,
                    )
                    if args.save_models:
                        torch.save(
                            model.state_dict(),
                            output_dir / f"mamba_{window_name}_{label_scheme}_{feature_set_name}.pt",
                        )
                else:
                    raise ValueError(f"Unknown model: {model_name}")

                metric = classification_metrics(y[test_idx], scores)
                row = {
                    "window": window_name,
                    "train_start": train_months[0],
                    "train_end": train_months[-1],
                    "label_start": future_months[0],
                    "label_end": future_months[-1],
                    "label_scheme": label_scheme,
                    "feature_set": feature_set_name,
                    "model": model_name,
                    "n_repos": len(repos),
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "positive_train": int(y[train_idx].sum()),
                    "positive_test": int(y[test_idx].sum()),
                    **metric,
                }
                metrics_rows.append(row)
                print(
                    f"  {label_scheme:24s} {feature_set_name:20s} "
                    f"ROC-AUC={metric['roc_auc']:.4f} PR-AUC={metric['pr_auc']:.4f}"
                )

                if weights is not None:
                    importance_rows.extend(feature_importance_rows(
                        weights,
                        features,
                        seq_len,
                        {
                            "window": window_name,
                            "label_scheme": label_scheme,
                            "feature_set": feature_set_name,
                            "model": model_name,
                        },
                    ))

    write_csv(output_dir / "maintenance_experiment_metrics.csv", metrics_rows)
    write_csv(output_dir / "maintenance_label_diagnostics.csv", label_rows)
    write_csv(output_dir / "maintenance_feature_importance.csv", importance_rows)

    metadata = {
        "created_at": datetime.now().isoformat(),
        "script": str(Path(__file__).resolve()),
        "monthly_dir": str(args.monthly_dir.resolve()),
        "crates_csv": str(args.crates_csv.resolve()),
        "train_months": TRAIN_MONTHS,
        "label_months": LABEL_MONTHS,
        "model": args.model,
        "feature_sets": args.feature_sets,
        "label_schemes": args.label_schemes,
        "windows": args.windows,
        "max_windows": args.max_windows,
        "max_repos": args.max_repos,
        "torch_available": HAS_TORCH,
        "repo_count": len(repos),
        "months_loaded": loaded_months,
        "load_meta": load_meta,
        "feature_definitions": FEATURE_SETS,
        "label_definitions": {
            "legacy_any": "push, opened issue, opened/merged PR, or any active contributor in future window",
            "maintainer_response": "push/commit, release, merged PR, issue closure, or maintainer-side comment/review in future window",
            "maintainer_role_only": "future maintainer-associated contributors/comments/reviews only",
            "user_initiated": "future opened issues/PRs, external comments/reviews, stars, or forks",
        },
    }
    with (output_dir / "maintenance_experiment_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    if repo_to_crate:
        latest_window, latest_train, latest_future = specs[-1]
        latest_features = FEATURE_SETS[args.feature_sets[0]]
        X, repo_names = build_sequence_matrix(repo_timeseries, latest_train, latest_features, repos=repos)
        y = build_labels(repo_timeseries, repos, latest_future, args.label_schemes[0])
        train_idx, test_idx = stratified_train_test_split(y, test_size=args.test_size, seed=args.seed)
        scaler = MinMax.fit(X[train_idx].reshape(-1, X.shape[2]))
        X_scaled = scaler.transform(X.reshape(-1, X.shape[2])).reshape(X.shape)
        if args.model == "logistic":
            scores, _ = train_logistic_probe(
                X_scaled[train_idx], y[train_idx], X_scaled, epochs=args.epochs, lr=args.learning_rate, l2=args.l2
            )
        else:
            # Reuse a final Mamba fit on the latest window for all-repo scores.
            scores, _ = train_mamba(
                X_scaled[train_idx], y[train_idx], X_scaled, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed
            )
        prediction_rows = [
            {
                "repo": repo,
                "crate_name": repo_to_crate.get(repo, ""),
                "activity_probability": float(score),
            }
            for repo, score in zip(repo_names, scores)
            if repo_to_crate.get(repo)
        ]
        prediction_rows.sort(key=lambda row: row["activity_probability"], reverse=True)
        write_csv(output_dir / "latest_window_activity_predictions.csv", prediction_rows)
        with (output_dir / "latest_window_scaler.pkl").open("wb") as handle:
            pickle.dump(scaler, handle)

    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reviewer-focused maintenance activity prediction experiments.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--monthly-dir", type=Path, default=DEFAULT_MONTHLY_DIR)
    parser.add_argument("--crates-csv", type=Path, default=DEFAULT_CRATES_CSV)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model", choices=["logistic", "mamba"], default="logistic")
    parser.add_argument("--windows", choices=["latest", "sliding"], default="latest")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--max-repos", type=int, default=None, help="Debug/smoke-test limit.")
    parser.add_argument("--feature-sets", nargs="+", choices=sorted(FEATURE_SETS), default=["original", "role_aware", "maintainer_focused"])
    parser.add_argument("--label-schemes", nargs="+", choices=sorted(LABEL_SCHEMES), default=["legacy_any", "maintainer_response", "maintainer_role_only"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--save-models", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.model == "mamba" and not HAS_TORCH:
        raise SystemExit("PyTorch is not installed in this environment; rerun with --model logistic or install torch.")
    output_dir = run_experiment(args)
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
