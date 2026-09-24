#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create a natural-layout illustration of Tokio's dependency neighborhood.

The figure mirrors the structural-importance definition used elsewhere in the
experiment:

    edge i -> j means crate i depends on crate j
    node area is scaled by downloads(v)

The two closest transitive levels of dependents and dependencies are shown.
Downloads are written below each node and represented by strongly contrasting
node areas. NetworkX's spring layout determines node positions.
"""

from __future__ import annotations

import argparse
import json
import math
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
GRAPH_DIR = BASE_DIR.parent / "graph"
CACHE_VERSION = 1


def human_number(value: float) -> str:
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.1f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:.0f}"


def load_crates(crates_path: Path) -> pd.DataFrame:
    crates = pd.read_csv(crates_path, usecols=["id", "name"])
    crates["id"] = crates["id"].astype(int)
    return crates


def load_latest_versions(versions_path: Path) -> tuple[dict[int, int], dict[int, int]]:
    latest: dict[int, tuple[tuple[int, int, int], int]] = {}
    usecols = ["id", "crate_id", "created_at", "updated_at", "yanked"]
    for chunk in pd.read_csv(versions_path, usecols=usecols, chunksize=250_000):
        yanked = chunk["yanked"].astype(str).str.lower().isin({"t", "true", "1"})
        chunk = chunk[~yanked].copy()
        if chunk.empty:
            continue
        chunk["id"] = chunk["id"].astype(int)
        chunk["crate_id"] = chunk["crate_id"].astype(int)
        chunk["updated_sort"] = pd.to_datetime(
            chunk["updated_at"], errors="coerce", utc=True
        ).astype("int64")
        chunk["created_sort"] = pd.to_datetime(
            chunk["created_at"], errors="coerce", utc=True
        ).astype("int64")
        candidates = chunk.sort_values(
            ["crate_id", "updated_sort", "created_sort", "id"]
        ).groupby("crate_id", sort=False).tail(1)
        for row in candidates[
            ["crate_id", "id", "updated_sort", "created_sort"]
        ].itertuples(index=False):
            crate_id = int(row.crate_id)
            version_id = int(row.id)
            key = (int(row.updated_sort), int(row.created_sort), version_id)
            current = latest.get(crate_id)
            if current is None or key > current[0]:
                latest[crate_id] = (key, version_id)
    if not latest:
        raise RuntimeError("No versions found for open-source crates.")
    latest_version = {
        crate_id: version_id for crate_id, (_, version_id) in latest.items()
    }
    version_to_crate = {
        version_id: crate_id for crate_id, version_id in latest_version.items()
    }
    return latest_version, version_to_crate


def load_latest_dependency_edges(
    dependencies_path: Path,
    latest_version: dict[int, int],
    version_to_crate: dict[int, int],
    crate_ids: set[int],
) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    latest_version_ids = set(latest_version.values())
    forward: dict[int, set[int]] = defaultdict(set)
    reverse: dict[int, set[int]] = defaultdict(set)
    usecols = ["version_id", "crate_id", "kind"]
    for chunk in pd.read_csv(dependencies_path, usecols=usecols, chunksize=500_000):
        chunk = chunk[chunk["version_id"].isin(latest_version_ids)].copy()
        if chunk.empty:
            continue
        chunk = chunk[pd.to_numeric(chunk["kind"], errors="coerce").fillna(0).eq(0)]
        chunk["from_crate"] = chunk["version_id"].map(version_to_crate)
        chunk = chunk.dropna(subset=["from_crate", "crate_id"])
        chunk["from_crate"] = chunk["from_crate"].astype(int)
        chunk["to_crate"] = chunk["crate_id"].astype(int)
        chunk = chunk[chunk["from_crate"].isin(crate_ids) & chunk["to_crate"].isin(crate_ids)]
        chunk = chunk[chunk["from_crate"].ne(chunk["to_crate"])]
        for row in chunk[["from_crate", "to_crate"]].itertuples(index=False):
            source = int(row.from_crate)
            target = int(row.to_crate)
            forward[source].add(target)
            reverse[target].add(source)
    return dict(forward), dict(reverse)


def select_side(
    focal_id: int,
    adjacency: dict[int, set[int]],
    downloads: pd.Series,
    max_depth: int,
    max_nodes_per_level: int,
    layer_sign: int,
    excluded: set[int],
) -> dict[int, int]:
    layers: dict[int, int] = {}
    seen = {focal_id, *excluded}
    frontier = {focal_id}
    for depth in range(1, max_depth + 1):
        candidates = {
            neighbor
            for node in frontier
            for neighbor in adjacency.get(node, set())
            if neighbor not in seen
        }
        selected = sorted(
            candidates,
            key=lambda crate_id: (-float(downloads.get(crate_id, 0)), crate_id),
        )[:max_nodes_per_level]
        if not selected:
            break
        for crate_id in selected:
            layers[crate_id] = layer_sign * depth
        seen.update(selected)
        frontier = set(selected)
    return layers


def select_neighborhood(
    focal_id: int,
    forward: dict[int, set[int]],
    reverse: dict[int, set[int]],
    downloads: pd.Series,
    max_depth: int,
    max_nodes_per_level: int,
) -> tuple[dict[int, int], set[tuple[int, int]]]:
    dependency_layers = select_side(
        focal_id,
        forward,
        downloads,
        max_depth,
        max_nodes_per_level,
        1,
        set(),
    )
    dependent_layers = select_side(
        focal_id,
        reverse,
        downloads,
        max_depth,
        max_nodes_per_level,
        -1,
        set(dependency_layers),
    )
    layers = {focal_id: 0, **dependency_layers, **dependent_layers}
    selected_ids = set(layers)
    edges = {
        (source, target)
        for source in selected_ids
        for target in forward.get(source, set())
        if target in selected_ids and layers[target] == layers[source] + 1
    }
    return layers, edges


def source_fingerprints(paths: dict[str, Path]) -> dict[str, dict[str, int | str]]:
    fingerprints = {}
    for name, path in paths.items():
        stat = path.stat()
        fingerprints[name] = {
            "path": str(path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return fingerprints


def load_graph_cache(
    path: Path,
    expected_config: dict[str, int | str],
    expected_sources: dict[str, dict[str, int | str]],
) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            cached = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    if (
        cached.get("cache_version") != CACHE_VERSION
        or cached.get("config") != expected_config
        or cached.get("sources") != expected_sources
        or not cached.get("nodes")
    ):
        return None
    return cached


def save_graph_cache(
    path: Path,
    config: dict[str, int | str],
    sources: dict[str, dict[str, int | str]],
    focal_id: int,
    focal_name: str,
    layers: dict[int, int],
    edges: set[tuple[int, int]],
    crates: pd.DataFrame,
    downloads: pd.Series,
) -> dict:
    id_to_name = dict(zip(crates["id"].astype(int), crates["name"].astype(str)))
    cached = {
        "cache_version": CACHE_VERSION,
        "config": config,
        "sources": sources,
        "focal_id": focal_id,
        "focal_name": focal_name,
        "nodes": [
            {
                "id": crate_id,
                "name": id_to_name.get(crate_id, str(crate_id)),
                "downloads": int(downloads.get(crate_id, 0)),
                "layer": layer,
            }
            for crate_id, layer in sorted(layers.items(), key=lambda item: (item[1], item[0]))
        ],
        "edges": [list(edge) for edge in sorted(edges)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(cached, handle, indent=2)
    temporary_path.replace(path)
    return cached


def unpack_graph_cache(
    cached: dict,
) -> tuple[int, str, dict[int, int], set[tuple[int, int]], pd.DataFrame, pd.Series]:
    nodes = cached["nodes"]
    crates = pd.DataFrame(
        {"id": [node["id"] for node in nodes], "name": [node["name"] for node in nodes]}
    )
    downloads = pd.Series(
        {int(node["id"]): int(node["downloads"]) for node in nodes}, dtype="int64"
    )
    layers = {int(node["id"]): int(node["layer"]) for node in nodes}
    edges = {(int(source), int(target)) for source, target in cached["edges"]}
    return (
        int(cached["focal_id"]),
        str(cached["focal_name"]),
        layers,
        edges,
        crates,
        downloads,
    )


def scaled_node_sizes(node_ids: list[int], downloads: pd.Series) -> list[float]:
    maximum_downloads = max(float(downloads.get(node, 0)) for node in node_ids)
    minimum_area = 2_200.0
    area_range = 23_000.0
    if maximum_downloads <= 0:
        return [minimum_area for _ in node_ids]
    return [
        minimum_area
        + area_range * max(0.0, float(downloads.get(node, 0))) / maximum_downloads
        for node in node_ids
    ]


def node_color(node: int, focal_id: int, layers: dict[int, int]) -> str:
    if node == focal_id:
        return "#7A2048"
    layer = layers[node]
    if layer == -1:
        return "#D55E00"
    if layer < -1:
        return "#F2B38A"
    if layer == 1:
        return "#0072B2"
    return "#93C9E2"


def orient_positions(
    positions: dict[int, tuple[float, float]],
    focal_id: int,
    layers: dict[int, int],
) -> dict[int, tuple[float, float]]:
    oriented = {}
    for node, (x, natural_y) in positions.items():
        layer = layers[node]
        if node == focal_id:
            oriented[node] = (0.0, 0.0)
            continue
        distance = 0.38 + 0.44 * (abs(layer) - 1)
        y = math.copysign(distance, layer) + 0.1 * natural_y
        oriented[node] = (x, y)
    return oriented


def separate_overlapping_nodes(
    positions: dict[int, tuple[float, float]],
    node_ids: list[int],
    node_sizes: list[float],
    focal_id: int,
    layers: dict[int, int],
    fig,
    ax,
) -> dict[int, tuple[float, float]]:
    fig.canvas.draw()
    to_pixels = ax.transData.transform
    to_data = ax.transData.inverted().transform
    pixels = {node: list(to_pixels(positions[node])) for node in node_ids}
    radii = {
        node: math.sqrt(size / math.pi) * fig.dpi / 72.0
        for node, size in zip(node_ids, node_sizes)
    }
    bounds = ax.get_window_extent()
    focal_position = list(to_pixels((0.0, 0.0)))
    focal_radius = radii[focal_id]

    for _ in range(200):
        moved = False
        for index, source in enumerate(node_ids):
            for target in node_ids[index + 1 :]:
                delta_x = pixels[target][0] - pixels[source][0]
                delta_y = pixels[target][1] - pixels[source][1]
                distance = math.hypot(delta_x, delta_y)
                minimum_distance = radii[source] + radii[target] + 22.0
                if distance >= minimum_distance:
                    continue
                if distance == 0:
                    delta_x, delta_y, distance = 1.0, 0.0, 1.0
                shift = (minimum_distance - distance) / 2.0
                shift_x = delta_x / distance * shift
                shift_y = delta_y / distance * shift
                if source == focal_id:
                    pixels[target][0] += 2.0 * shift_x
                    pixels[target][1] += 2.0 * shift_y
                elif target == focal_id:
                    pixels[source][0] -= 2.0 * shift_x
                    pixels[source][1] -= 2.0 * shift_y
                else:
                    pixels[source][0] -= shift_x
                    pixels[source][1] -= shift_y
                    pixels[target][0] += shift_x
                    pixels[target][1] += shift_y
                moved = True

        for node in node_ids:
            if node == focal_id:
                pixels[node] = focal_position.copy()
                continue
            radius = radii[node]
            pixels[node][0] = min(
                bounds.x1 - radius, max(bounds.x0 + radius, pixels[node][0])
            )
            if layers[node] > 0:
                pixels[node][1] = min(
                    bounds.y1 - radius - 24.0,
                    max(
                        focal_position[1] + focal_radius + radius + 18.0,
                        pixels[node][1],
                    ),
                )
            else:
                pixels[node][1] = max(
                    bounds.y0 + radius + 24.0,
                    min(
                        focal_position[1] - focal_radius - radius - 18.0,
                        pixels[node][1],
                    ),
                )
        if not moved:
            break

    return {node: tuple(to_data(pixels[node])) for node in node_ids}


def plot_graph(
    focal_id: int,
    layers: dict[int, int],
    edges: set[tuple[int, int]],
    crates: pd.DataFrame,
    downloads: pd.Series,
    output_png: Path,
    output_eps: Path,
    output_pdf: Path,
) -> None:
    id_to_name = dict(zip(crates["id"].astype(int), crates["name"].astype(str)))
    node_ids = sorted(id_to_name)
    graph = nx.DiGraph()
    graph.add_nodes_from(node_ids)
    graph.add_edges_from(edges)
    positions = nx.kamada_kawai_layout(graph.to_undirected())
    positions = orient_positions(positions, focal_id, layers)
    node_sizes = scaled_node_sizes(node_ids, downloads)
    node_colors = [node_color(node, focal_id, layers) for node in node_ids]

    fig, ax = plt.subplots(figsize=(18, 14))
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.axis("off")
    positions = separate_overlapping_nodes(
        positions, node_ids, node_sizes, focal_id, layers, fig, ax
    )

    nx.draw_networkx_nodes(
        graph,
        positions,
        nodelist=node_ids,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="#333333",
        linewidths=1.2,
        ax=ax,
    )
    nx.draw_networkx_edges(
        graph,
        positions,
        nodelist=node_ids,
        node_size=node_sizes,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=16,
        ax=ax,
    )

    for node, size in zip(node_ids, node_sizes):
        x, y = positions[node]
        name = id_to_name[node]
        label = textwrap.fill(name, width=8, break_long_words=True)
        label_size = 22 if len(name) <= 8 else (18 if len(name) <= 20 else 11)
        text_color = "white" if node == focal_id or abs(layers[node]) == 1 else "black"
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            color=text_color,
            fontsize=label_size,
            fontweight="bold",
            linespacing=0.9,
            zorder=4,
        )
        ax.annotate(
            human_number(float(downloads.get(node, 0))),
            xy=(x, y),
            xytext=(0, -(math.sqrt(size) / 2 + 8)),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=12,
            color="black",
            zorder=4,
        )

    fig.tight_layout(pad=0.25)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=200, facecolor="white")
    fig.savefig(output_eps, format="eps", facecolor="white")
    fig.savefig(output_pdf, format="pdf", facecolor="white")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize a cached dependency and dependent graph.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--crate", default="tokio", help="Focal crate name.")
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--max-nodes-per-level", type=int, default=6)
    parser.add_argument("--crates", type=Path, default=DATA_DIR / "crates.csv")
    parser.add_argument("--versions", type=Path, default=DATA_DIR / "versions.csv")
    parser.add_argument("--dependencies", type=Path, default=DATA_DIR / "dependencies.csv")
    parser.add_argument("--downloads", type=Path, default=DATA_DIR / "crate_downloads.csv")
    parser.add_argument("--output-png", type=Path, default=GRAPH_DIR / "dependency_graph_weight_illustration.png")
    parser.add_argument("--output-eps", type=Path, default=GRAPH_DIR / "dependency_graph_weight_illustration.eps")
    parser.add_argument("--output-pdf", type=Path, default=GRAPH_DIR / "dependency_graph_weight_illustration.pdf")
    parser.add_argument(
        "--graph-cache",
        type=Path,
        default=GRAPH_DIR / "dependency_graph_weight_illustration_graph.json",
        help="Reusable selected graph data; valid caches skip the large CSV scans.",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Ignore and replace an existing graph cache.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_depth < 1:
        raise SystemExit("--max-depth must be at least 1.")
    if args.max_nodes_per_level < 1:
        raise SystemExit("--max-nodes-per-level must be at least 1.")

    source_paths = {
        "crates": args.crates,
        "versions": args.versions,
        "dependencies": args.dependencies,
        "downloads": args.downloads,
    }
    fingerprints = source_fingerprints(source_paths)
    cache_config = {
        "crate": args.crate.lower(),
        "max_depth": args.max_depth,
        "max_nodes_per_level": args.max_nodes_per_level,
    }
    cached = None
    if not args.rebuild_cache:
        cached = load_graph_cache(args.graph_cache, cache_config, fingerprints)

    if cached is not None:
        print(f"Loading graph cache: {args.graph_cache}")
    else:
        print("Loading crate list...")
        crates = load_crates(args.crates)
        crate_ids = set(crates["id"].astype(int))
        focal_matches = crates[
            crates["name"].astype(str).str.lower().eq(args.crate.lower())
        ]
        if focal_matches.empty:
            raise SystemExit(f"Focal crate '{args.crate}' was not found.")
        focal_id = int(focal_matches.iloc[0]["id"])
        focal_name = str(focal_matches.iloc[0]["name"])

        print("Loading crate downloads...")
        downloads_df = pd.read_csv(args.downloads, usecols=["crate_id", "downloads"])
        downloads = downloads_df.set_index("crate_id")["downloads"]

        print("Resolving latest versions...")
        latest_version, version_to_crate = load_latest_versions(args.versions)

        print("Loading latest normal dependency edges...")
        forward, reverse = load_latest_dependency_edges(
            args.dependencies, latest_version, version_to_crate, crate_ids
        )
        layers, edges = select_neighborhood(
            focal_id,
            forward,
            reverse,
            downloads,
            args.max_depth,
            args.max_nodes_per_level,
        )
        cached = save_graph_cache(
            args.graph_cache,
            cache_config,
            fingerprints,
            focal_id,
            focal_name,
            layers,
            edges,
            crates,
            downloads,
        )
        print(f"Saved graph cache: {args.graph_cache}")

    focal_id, focal_name, layers, edges, crates, downloads = unpack_graph_cache(cached)
    dependency_count = sum(layer > 0 for layer in layers.values())
    dependent_count = sum(layer < 0 for layer in layers.values())
    if not dependency_count or not dependent_count:
        raise SystemExit(
            f"Expected both dependencies and dependents for focal crate '{focal_name}'."
        )

    print(
        f"Drawing {focal_name}: {dependent_count} dependents, "
        f"{dependency_count} dependencies, {len(edges)} directed edges..."
    )
    plot_graph(
        focal_id,
        layers,
        edges,
        crates,
        downloads,
        args.output_png,
        args.output_eps,
        args.output_pdf,
    )
    print(f"Saved PNG: {args.output_png}")
    print(f"Saved EPS: {args.output_eps}")
    print(f"Saved PDF: {args.output_pdf}")


if __name__ == "__main__":
    main()
