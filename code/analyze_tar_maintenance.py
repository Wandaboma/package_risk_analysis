#!/usr/bin/env python3
"""Analyze a crate's local dependency neighborhood and maintenance signals."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any


CSV_FIELD_LIMIT = 100_000_000
NORMAL_DEPENDENCY_KIND = "0"


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crate", default="tar")
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "result" / "tar_maintenance_analysis",
    )
    return parser.parse_args()


def latest_version_key(row: dict[str, str]) -> tuple[str, str, int]:
    return (
        row.get("updated_at") or "",
        row.get("created_at") or "",
        int(row["id"]),
    )


def load_crates(path: Path) -> dict[int, dict[str, str]]:
    fields = (
        "id",
        "name",
        "description",
        "documentation",
        "homepage",
        "repository",
        "created_at",
        "updated_at",
    )
    crates: dict[int, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            crate_id = int(row["id"])
            crates[crate_id] = {field: row.get(field, "") for field in fields}
    return crates


def load_latest_versions(path: Path) -> dict[int, dict[str, str]]:
    retained_fields = (
        "id",
        "crate_id",
        "num",
        "created_at",
        "updated_at",
        "downloads",
        "license",
        "rust_version",
        "repository",
        "yanked",
    )
    latest: dict[int, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            crate_id = int(row["crate_id"])
            current = latest.get(crate_id)
            if current is None or latest_version_key(row) > latest_version_key(current):
                latest[crate_id] = {
                    field: row.get(field, "") for field in retained_fields
                }
    return latest


def load_downloads(path: Path) -> dict[int, int]:
    downloads: dict[int, int] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            downloads[int(row["crate_id"])] = int(row["downloads"] or 0)
    return downloads


def build_latest_normal_graph(
    path: Path,
    latest_versions: dict[int, dict[str, str]],
) -> tuple[
    dict[int, set[int]],
    dict[int, set[int]],
    dict[tuple[int, int], dict[str, str]],
]:
    version_to_crate = {
        int(version["id"]): crate_id
        for crate_id, version in latest_versions.items()
    }
    forward: dict[int, set[int]] = defaultdict(set)
    reverse: dict[int, set[int]] = defaultdict(set)
    edge_details: dict[tuple[int, int], dict[str, str]] = {}

    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("kind") != NORMAL_DEPENDENCY_KIND:
                continue
            from_crate = version_to_crate.get(int(row["version_id"]))
            if from_crate is None:
                continue
            to_crate = int(row["crate_id"])
            if from_crate == to_crate:
                continue
            forward[from_crate].add(to_crate)
            reverse[to_crate].add(from_crate)
            edge_details[(from_crate, to_crate)] = {
                "requirement": row.get("req", ""),
                "optional": row.get("optional", ""),
                "target": row.get("target", ""),
            }
    return forward, reverse, edge_details


def shortest_reachability(graph: dict[int, set[int]], start: int) -> dict[int, int]:
    depths: dict[int, int] = {}
    queue = deque([(start, 0)])
    while queue:
        node, depth = queue.popleft()
        for neighbor in graph.get(node, ()):
            if neighbor == start or neighbor in depths:
                continue
            depths[neighbor] = depth + 1
            queue.append((neighbor, depth + 1))
    return depths


def crate_record(
    crate_id: int,
    depth: int,
    crates: dict[int, dict[str, str]],
    latest_versions: dict[int, dict[str, str]],
    downloads: dict[int, int],
    forward: dict[int, set[int]],
    reverse: dict[int, set[int]],
) -> dict[str, Any]:
    crate = crates.get(crate_id, {})
    version = latest_versions.get(crate_id, {})
    return {
        "crate_id": crate_id,
        "name": crate.get("name", ""),
        "depth": depth,
        "direct": depth == 1,
        "downloads": downloads.get(crate_id, 0),
        "latest_version": version.get("num", ""),
        "latest_version_created_at": version.get("created_at", ""),
        "crate_updated_at": crate.get("updated_at", ""),
        "repository": crate.get("repository", ""),
        "documentation": crate.get("documentation", ""),
        "description": (crate.get("description", "") or "").strip(),
        "normal_dependency_count": len(forward.get(crate_id, ())),
        "normal_dependent_count": len(reverse.get(crate_id, ())),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    csv.field_size_limit(CSV_FIELD_LIMIT)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    crates = load_crates(args.data_dir / "crates.csv")
    matches = [crate_id for crate_id, row in crates.items() if row["name"] == args.crate]
    if len(matches) != 1:
        raise ValueError(f"Expected one crate named {args.crate!r}, found {len(matches)}")
    crate_id = matches[0]

    latest_versions = load_latest_versions(args.data_dir / "versions.csv")
    downloads = load_downloads(args.data_dir / "crate_downloads.csv")
    forward, reverse, edge_details = build_latest_normal_graph(
        args.data_dir / "dependencies.csv", latest_versions
    )

    dependency_depths = shortest_reachability(forward, crate_id)
    dependent_depths = shortest_reachability(reverse, crate_id)
    dependencies = [
        crate_record(
            node, depth, crates, latest_versions, downloads, forward, reverse
        )
        for node, depth in dependency_depths.items()
    ]
    dependents = [
        crate_record(
            node, depth, crates, latest_versions, downloads, forward, reverse
        )
        for node, depth in dependent_depths.items()
    ]
    sort_key = lambda row: (row["depth"], -row["downloads"], row["name"])
    dependencies.sort(key=sort_key)
    dependents.sort(key=sort_key)

    direct_edges = []
    for dependency_id in sorted(
        forward.get(crate_id, ()), key=lambda item: crates.get(item, {}).get("name", "")
    ):
        direct_edges.append(
            {
                "name": crates.get(dependency_id, {}).get("name", ""),
                "crate_id": dependency_id,
                **edge_details[(crate_id, dependency_id)],
            }
        )

    crate = crates[crate_id]
    latest_version = latest_versions.get(crate_id, {})
    summary = {
        "graph_semantics": (
            "Latest dumped version of each crate; normal dependencies (kind=0), "
            "including optional normal dependencies."
        ),
        "dataset_latest_version_updated_at": max(
            (version.get("updated_at", "") for version in latest_versions.values()),
            default="",
        ),
        "download_semantics": "Aggregate crate download count from crate_downloads.csv.",
        "crate": {
            **crate,
            "crate_id": crate_id,
            "downloads": downloads.get(crate_id, 0),
            "latest_version": latest_version,
        },
        "direct_dependencies": direct_edges,
        "transitive_dependency_count": len(dependencies),
        "transitive_dependent_count": len(dependents),
        "direct_dependent_count": sum(row["direct"] for row in dependents),
        "transitive_dependent_downloads_sum": sum(
            row["downloads"] for row in dependents
        ),
        "top_transitive_dependents_by_downloads": sorted(
            dependents, key=lambda row: (-row["downloads"], row["name"])
        )[:20],
    }

    write_csv(args.output_dir / "transitive_dependencies.csv", dependencies)
    write_csv(args.output_dir / "transitive_dependents.csv", dependents)
    with (args.output_dir / "local_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=True)

    print(json.dumps({
        "crate": args.crate,
        "crate_id": crate_id,
        "dependencies": len(dependencies),
        "dependents": len(dependents),
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()