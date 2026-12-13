"""DeepLib-style LSTM adapted to cross-crate replacement ranking.

The original DeepLib predicts a future *version of the same library*. This script
keeps its supervised LSTM/sequence-learning idea but changes the target to a
replacement crate. Every reported prediction is out-of-fold.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import (
    TOP_K,
    dense_hashed_tfidf,
    load_candidate_index,
    load_modal_texts,
    load_pairs,
    resolve_repo_root,
    stable_hash,
    write_outputs,
)


class DeepLibAdapted(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(feature_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, feature_dim)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.lstm(sequence)
        return F.normalize(self.output(encoded[:, -1, :]), dim=1)


def parse_args() -> argparse.Namespace:
    root = resolve_repo_root(__file__)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--feature-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--negatives", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=20261029)
    return parser.parse_args()


def train_fold(
    sequences: torch.Tensor,
    targets: torch.Tensor,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    train_pair_indices: np.ndarray,
    args: argparse.Namespace,
    fold: int,
) -> DeepLibAdapted:
    torch.manual_seed(args.seed + fold)
    model = DeepLibAdapted(args.feature_dim, args.hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rng = np.random.default_rng(args.seed + fold)

    for epoch in range(args.epochs):
        shuffled = rng.permutation(train_pair_indices)
        epoch_loss = 0.0
        batches = 0
        model.train()
        for start in range(0, len(shuffled), args.batch_size):
            batch_ids = shuffled[start : start + args.batch_size]
            src = torch.from_numpy(source_indices[batch_ids]).long()
            pos_idx = torch.from_numpy(target_indices[batch_ids]).long()
            neg_idx = torch.from_numpy(
                rng.integers(0, targets.shape[0], size=(len(batch_ids), args.negatives), dtype=np.int64)
            )

            query = model(sequences[src])
            positive = targets[pos_idx]
            negative = targets[neg_idx]
            positive_score = (query * positive).sum(dim=1, keepdim=True)
            negative_score = torch.einsum("bd,bnd->bn", query, negative)
            loss = F.softplus(0.2 - positive_score + negative_score).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
            batches += 1
        if (epoch + 1) % 20 == 0:
            print(f"fold={fold} epoch={epoch + 1} loss={epoch_loss / max(batches, 1):.6f}", flush=True)
    return model.eval()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    names, _, name_to_idx, crate_id_to_idx = load_candidate_index(args.data_dir)
    pairs = load_pairs(args.data_dir, name_to_idx)
    modal_texts = load_modal_texts(args.data_dir, names, crate_id_to_idx)
    modality_features = [dense_hashed_tfidf(texts, args.feature_dim) for texts in modal_texts]
    sequences = torch.from_numpy(np.stack(modality_features, axis=1)).float()
    target_features = np.mean(np.stack(modality_features, axis=0), axis=0)
    target_features /= np.maximum(np.linalg.norm(target_features, axis=1, keepdims=True), 1e-12)
    targets = torch.from_numpy(target_features.astype(np.float32))

    source_indices = np.asarray([name_to_idx[pair.deprecated.lower()] for pair in pairs], dtype=np.int64)
    target_indices = np.asarray([name_to_idx[pair.replacement.lower()] for pair in pairs], dtype=np.int64)
    fold_ids = np.asarray(
        [stable_hash(pair.deprecated.lower()) % args.folds for pair in pairs],
        dtype=np.int64,
    )

    rows_by_index: dict[int, dict[str, object]] = {}
    all_pair_indices = np.arange(len(pairs), dtype=np.int64)
    candidate_indices = torch.arange(len(names), dtype=torch.long)

    for fold in range(args.folds):
        train_ids = all_pair_indices[fold_ids != fold]
        test_ids = all_pair_indices[fold_ids == fold]
        print(f"DeepLib fold {fold + 1}/{args.folds}: train={len(train_ids)} test={len(test_ids)}", flush=True)
        model = train_fold(
            sequences,
            targets,
            source_indices,
            target_indices,
            train_ids,
            args,
            fold,
        )
        with torch.no_grad():
            for start in range(0, len(test_ids), 16):
                batch_ids = test_ids[start : start + 16]
                src = torch.from_numpy(source_indices[batch_ids]).long()
                query = model(sequences[src])
                score_batch = query @ targets.T
                for local, pair_idx in enumerate(batch_ids.tolist()):
                    query_idx = int(source_indices[pair_idx])
                    replacement_idx = int(target_indices[pair_idx])
                    scores = score_batch[local]
                    scores[query_idx] = -torch.inf
                    target_score = scores[replacement_idx]
                    rank = 1 + int(torch.count_nonzero(scores > target_score + 1e-12))
                    tied_before = (torch.isclose(scores, target_score, atol=1e-12, rtol=0.0)) & (
                        candidate_indices < replacement_idx
                    )
                    rank += int(torch.count_nonzero(tied_before))
                    top = torch.topk(scores, k=5, largest=True, sorted=True).indices.tolist()
                    pair = pairs[pair_idx]
                    rows_by_index[pair_idx] = {
                        "deprecated": pair.deprecated,
                        "replacement": pair.replacement,
                        "fold": fold,
                        "rank_of_replacement": rank,
                        "top5_recommendations": ", ".join(names[idx] for idx in top),
                        **{f"hit@{k}": int(rank <= k) for k in TOP_K},
                    }

    rows = [rows_by_index[idx] for idx in range(len(pairs))]
    summary = write_outputs(
        args.output_dir,
        "deeplib_adapted",
        rows,
        {
            "candidate_count": len(names),
            "folds": args.folds,
            "epochs": args.epochs,
            "feature_dim": args.feature_dim,
            "hidden_dim": args.hidden_dim,
            "seed": args.seed,
            "protocol": "grouped deterministic out-of-fold ranking; all candidates; query crate excluded",
            "adaptation": "original next-version LSTM changed to cross-crate replacement ranking",
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
