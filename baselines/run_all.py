"""Run all six Rust replacement baselines or select a subset with --models."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPTS = {
    "migrationhelper": "migrationhelper_baseline.py",
    "xlibrec": "xlibrec_baseline.py",
    "crossrec": "crossrec_baseline.py",
    "deeplib": "deeplib_baseline.py",
}
GRAPH_MODELS = ("rgcn", "han")


def main() -> None:
    here = Path(__file__).resolve().parent
    models = (*SCRIPTS, *GRAPH_MODELS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=models, default=list(models))
    parser.add_argument("--data-dir", type=Path, default=here.parent / "data")
    parser.add_argument("--artifact-dir", type=Path, default=here / "artifacts")
    parser.add_argument("--output-dir", type=Path, default=here / "results")
    args = parser.parse_args()

    common_args = ["--data-dir", str(args.data_dir), "--output-dir", str(args.output_dir)]
    artifact_args = ["--artifact-dir", str(args.artifact_dir)]
    for name, script in SCRIPTS.items():
        if name in args.models:
            print(f"\n=== {name} ===", flush=True)
            extra = artifact_args if name in {"migrationhelper", "crossrec"} else []
            subprocess.run([sys.executable, "-B", str(here / script), *common_args, *extra], check=True)

    selected_graph_models = [name for name in GRAPH_MODELS if name in args.models]
    if selected_graph_models:
        subprocess.run(
            [sys.executable, "-B", str(here / "graph_baselines.py"), *common_args,
             *artifact_args, "--models", *selected_graph_models],
            check=True,
        )


if __name__ == "__main__":
    main()
