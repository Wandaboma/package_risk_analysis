"""Shared data loading and evaluation utilities for Rust replacement baselines."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


TOP_K = (1, 3, 5, 10, 20, 50)
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+.-]*")


@dataclass(frozen=True)
class ReplacementPair:
    deprecated: str
    replacement: str
    crate_id: str
    github_owner: str
    github_repo: str


def resolve_repo_root(script_file: str | Path) -> Path:
    """Resolve the repository root from a script directly under baselines/."""
    return Path(script_file).resolve().parents[1]


def stable_hash(value: str, *, digest_size: int = 8) -> int:
    return int.from_bytes(
        hashlib.blake2b(value.encode("utf-8", errors="ignore"), digest_size=digest_size).digest(),
        "little",
    )


def tokenize(text: str) -> list[str]:
    """Deterministic lightweight tokenizer suitable for crate metadata."""
    if not text:
        return []
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    out: list[str] = []
    for raw in TOKEN_RE.findall(expanded):
        for token in re.split(r"[_+.-]+", raw.lower()):
            if len(token) >= 2 and not token.isdigit():
                out.append(token)
    return out


def load_candidate_index(data_dir: Path) -> tuple[list[str], list[str], dict[str, int], dict[str, int]]:
    cache_path = data_dir / "embeddings_cache.npz"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing candidate index: {cache_path}")
    cache = np.load(cache_path, allow_pickle=True)
    names = [str(x) for x in cache["names"].tolist()]
    crate_ids = [str(x) for x in cache["crate_ids"].tolist()]
    name_to_idx = {name.lower(): idx for idx, name in enumerate(names)}
    crate_id_to_idx = {crate_id: idx for idx, crate_id in enumerate(crate_ids)}
    return names, crate_ids, name_to_idx, crate_id_to_idx


def load_pairs(data_dir: Path, name_to_idx: dict[str, int]) -> list[ReplacementPair]:
    pairs: list[ReplacementPair] = []
    seen: set[tuple[str, str]] = set()
    with (data_dir / "deprecated_pairs.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            deprecated = row.get("name", "").strip()
            replacement = row.get("replacement", "").strip()
            key = (deprecated.lower(), replacement.lower())
            if not deprecated or not replacement or key[0] == key[1] or key in seen:
                continue
            if key[0] not in name_to_idx or key[1] not in name_to_idx:
                continue
            seen.add(key)
            pairs.append(
                ReplacementPair(
                    deprecated=deprecated,
                    replacement=replacement,
                    crate_id=row.get("crate_id", ""),
                    github_owner=row.get("github_owner", ""),
                    github_repo=row.get("github_repo", ""),
                )
            )
    return pairs


def load_modal_texts(
    data_dir: Path,
    names: Sequence[str],
    crate_id_to_idx: dict[str, int],
) -> tuple[list[str], list[str], list[str]]:
    """Build the three XLibRec-style information channels from local Rust metadata.

    The Rust dump has no Stack Overflow post corpus. The functional summary fields are
    therefore mapped to the paper's three channels without using replacement labels:
    description, question/intent context, and answer/usage context.
    """
    n = len(names)
    description = [f"crate {name}" for name in names]
    question_context = [""] * n
    usage_context = [""] * n
    fields = {
        "description": ("functional_role", "capability_set", "domain_tags"),
        "question": ("api_intent", "capability_set", "key_inputs", "key_outputs"),
        "usage": (
            "architectural_position",
            "integration_pattern",
            "external_interfaces",
            "key_inputs",
            "key_outputs",
        ),
    }
    path = data_dir / "crate_function_conclude.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            idx = crate_id_to_idx.get(row.get("crate_id", "").strip())
            if idx is None:
                continue
            desc = " ".join(row.get(k, "") for k in fields["description"])
            question = " ".join(row.get(k, "") for k in fields["question"])
            usage = " ".join(row.get(k, "") for k in fields["usage"])
            description[idx] = f"crate {names[idx]} {desc}"
            question_context[idx] = question
            usage_context[idx] = usage
    return description, question_context, usage_context


def dense_hashed_tfidf(texts: Sequence[str], dim: int) -> np.ndarray:
    """Small deterministic dense TF-IDF representation used by DeepLib-adapted."""
    matrix = np.zeros((len(texts), dim), dtype=np.float32)
    doc_freq = np.zeros(dim, dtype=np.int64)
    for row_idx, text in enumerate(texts):
        counts: Counter[int] = Counter()
        for token in tokenize(text):
            bucket = stable_hash(token) % dim
            counts[bucket] += 1
        if not counts:
            continue
        indices = np.fromiter(counts.keys(), dtype=np.int64)
        values = np.fromiter(counts.values(), dtype=np.float32)
        matrix[row_idx, indices] = 1.0 + np.log(values)
        doc_freq[indices] += 1
    idf = np.log((1.0 + len(texts)) / (1.0 + doc_freq)) + 1.0
    matrix *= idf.astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix /= np.maximum(norms, 1e-12)
    return matrix


def rank_from_scores(scores: np.ndarray, replacement_idx: int) -> int:
    """One-based exact rank with deterministic candidate-index tie breaking."""
    target = float(scores[replacement_idx])
    higher = int(np.count_nonzero(scores > target + 1e-12))
    ties_before = int(np.count_nonzero(np.isclose(scores[:replacement_idx], target, atol=1e-12, rtol=0.0)))
    return 1 + higher + ties_before


def top_names(scores: np.ndarray, names: Sequence[str], k: int = 5) -> list[str]:
    k = min(k, len(scores))
    candidate = np.argpartition(-scores, k - 1)[:k]
    candidate = candidate[np.lexsort((candidate, -scores[candidate]))]
    return [names[int(idx)] for idx in candidate]


def metrics_from_ranks(ranks: Iterable[int]) -> dict[str, float | int]:
    arr = np.asarray(list(ranks), dtype=np.int64)
    metrics: dict[str, float | int] = {"pairs": int(arr.size)}
    for k in TOP_K:
        metrics[f"hit@{k}"] = float(np.mean(arr <= k)) if arr.size else 0.0
    metrics["mrr"] = float(np.mean(1.0 / arr)) if arr.size else 0.0
    metrics["median_rank"] = float(np.median(arr)) if arr.size else 0.0
    return metrics


def write_outputs(
    output_dir: Path,
    method: str,
    rows: list[dict[str, object]],
    extra_summary: dict[str, object] | None = None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = metrics_from_ranks(int(row["rank_of_replacement"]) for row in rows)
    summary: dict[str, object] = {"method": method, **metrics}
    if extra_summary:
        summary.update(extra_summary)

    csv_path = output_dir / f"{method}_predictions.csv"
    fieldnames = list(rows[0].keys()) if rows else ["deprecated", "replacement", "rank_of_replacement"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with (output_dir / f"{method}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return summary
