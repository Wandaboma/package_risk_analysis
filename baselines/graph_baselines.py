"""Train and evaluate the R-GCN and HAN adaptations on the same Rust graph."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import load_candidate_index, load_pairs, rank_from_scores, top_names, write_outputs
from graph_data import RELATIONS, SEED, GraphData, load_or_build_graph_data


class RGCNEncoder(nn.Module):
    """One relational convolution over shared pre-aggregated neighborhoods."""

    def __init__(self, input_dim: int, hidden_dim: int, relations: int):
        super().__init__()
        self.self_loop = nn.Linear(input_dim, hidden_dim, bias=False)
        self.relation = nn.ModuleList(
            nn.Linear(input_dim, hidden_dim, bias=False) for _ in range(relations)
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, signals: torch.Tensor) -> torch.Tensor:
        result = self.self_loop(x)
        for idx, layer in enumerate(self.relation):
            result = result + layer(signals[:, idx]) / len(self.relation)
        return F.normalize(F.relu(self.norm(result)), dim=-1)


class HANEncoder(nn.Module):
    """Semantic attention over the node's own features and its relation views."""

    def __init__(self, input_dim: int, hidden_dim: int, relations: int):
        super().__init__()
        self.views = nn.ModuleList(
            nn.Linear(input_dim, hidden_dim, bias=False) for _ in range(relations + 1)
        )
        self.semantic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1, bias=False)
        )

    def forward(self, x: torch.Tensor, signals: torch.Tensor) -> torch.Tensor:
        encoded = [torch.tanh(self.views[0](x))]
        for idx in range(signals.shape[1]):
            encoded.append(torch.tanh(self.views[idx + 1](signals[:, idx])))
        stack = torch.stack(encoded, dim=1)
        weights = torch.softmax(self.semantic(stack).squeeze(-1), dim=1)
        return F.normalize((stack * weights[:, :, None]).sum(dim=1), dim=-1)


ENCODERS = {"rgcn": RGCNEncoder, "han": HANEncoder}


def train_encoder(model: nn.Module, graph: GraphData, args: argparse.Namespace) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    started = time.perf_counter()
    if not len(graph.edge_src):
        raise ValueError("The graph has no positive training edges.")

    for epoch in range(args.epochs):
        order = rng.permutation(len(graph.edge_src))
        losses = []
        for offset in range(0, len(order), args.batch_size):
            batch = order[offset : offset + args.batch_size]
            size = len(batch)
            negative = rng.integers(0, len(graph.features), size=size, dtype=np.int64)
            nodes, inverse = np.unique(
                np.concatenate([graph.edge_src[batch], graph.edge_dst[batch], negative]),
                return_inverse=True,
            )
            inverse = torch.from_numpy(inverse).long()
            node_features = torch.from_numpy(graph.features[nodes])
            node_signals = torch.from_numpy(graph.signals[nodes])
            embedding = model(node_features, node_signals)
            source = embedding[inverse[:size]]
            target = embedding[inverse[size : 2 * size]]
            other = embedding[inverse[2 * size :]]
            positive_scores = (source * target).sum(dim=1)
            negative_scores = (source * other).sum(dim=1)
            loss = F.softplus(-positive_scores).mean() + F.softplus(negative_scores).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            if time.perf_counter() - started > args.max_model_seconds:
                raise TimeoutError("Graph training exceeded --max-model-seconds.")
        print(f"epoch {epoch + 1}/{args.epochs}: loss={np.mean(losses):.5f}", flush=True)

    model.eval()
    output = []
    with torch.no_grad():
        for offset in range(0, len(graph.features), args.batch_size):
            window = slice(offset, offset + args.batch_size)
            x = torch.from_numpy(graph.features[window])
            signals = torch.from_numpy(graph.signals[window])
            output.append(model(x, signals).numpy())
    return np.concatenate(output), float(np.mean(losses))


def evaluate(embeddings, pairs, name_to_idx, names):
    rows = []
    for offset in range(0, len(pairs), 16):
        batch = pairs[offset : offset + 16]
        sources = [name_to_idx[pair.deprecated.lower()] for pair in batch]
        scores = embeddings[sources] @ embeddings.T
        scores[np.arange(len(batch)), sources] = -np.inf
        for pair, values in zip(batch, scores):
            target = name_to_idx[pair.replacement.lower()]
            rows.append({
                "deprecated": pair.deprecated,
                "replacement": pair.replacement,
                "rank_of_replacement": rank_from_scores(values, target),
                "top5": "|".join(top_names(values, names)),
            })
    return rows


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=tuple(ENCODERS), default=list(ENCODERS))
    parser.add_argument("--data-dir", type=Path, default=here.parent / "data")
    parser.add_argument("--artifact-dir", type=Path, default=here / "artifacts")
    parser.add_argument("--output-dir", type=Path, default=here / "results")
    parser.add_argument("--feature-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--edges-per-relation", type=int, default=30_000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-model-seconds", type=float, default=300.0)
    args = parser.parse_args()
    for field in ("feature_dim", "hidden_dim", "edges_per_relation", "epochs", "batch_size", "threads", "max_model_seconds"):
        if getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    graph = load_or_build_graph_data(
        args.data_dir, args.artifact_dir,
        feature_dim=args.feature_dim, edges_per_relation=args.edges_per_relation,
    )
    names, _, name_to_idx, _ = load_candidate_index(args.data_dir)
    pairs = load_pairs(args.data_dir, name_to_idx)
    for name in dict.fromkeys(args.models):
        print(f"\n=== {name} ===", flush=True)
        torch.manual_seed(SEED)
        model = ENCODERS[name](args.feature_dim, args.hidden_dim, len(RELATIONS))
        embeddings, final_loss = train_encoder(model, graph, args)
        summary = write_outputs(args.output_dir, name, evaluate(embeddings, pairs, name_to_idx, names), {
            "candidate_count": len(names),
            "relations": list(RELATIONS),
            "feature_dim": args.feature_dim,
            "hidden_dim": args.hidden_dim,
            "epochs_completed": args.epochs,
            "batch_size": args.batch_size,
            "edges_per_relation_limit": args.edges_per_relation,
            "training_edges": int(len(graph.edge_src)),
            "final_loss": final_loss,
            "label_free_training": True,
            "seed": SEED,
        })
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
