# Rust package replacement baselines

The benchmark ranks candidate crates for each deprecated crate and checks the rank of its known replacement. The experiment uses the same index of 162,674 crates and 1,380 distinct replacement pairs for all six methods. Each ranking excludes the query crate. Hit@K is reported as a percentage. MRR is computed over the full ranking.

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Hit@20 | Hit@50 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MigrationHelper | 16.30 | 18.19 | 18.77 | 19.35 | 19.71 | 20.14 | 0.1743 |
| XLibRec | 17.17 | 28.84 | 34.86 | 42.46 | 49.86 | 59.13 | 0.2561 |
| CrossRec | 1.16 | 2.54 | 3.99 | 5.22 | 6.52 | 7.25 | 0.0241 |
| DeepLib | 4.57 | 9.57 | 11.96 | 15.43 | 18.26 | 23.04 | 0.0814 |
| R-GCN | 2.90 | 4.71 | 5.43 | 7.03 | 8.62 | 10.36 | 0.0434 |
| HAN | 13.62 | 20.58 | 24.20 | 28.70 | 33.26 | 37.97 | 0.1866 |

## Run

From the repository root, with Python 3.10 or later and the benchmark snapshot available:

```sh
python -m pip install -r baselines/requirements.txt
python baselines/run_all.py --data-dir /path/to/rust-snapshot
```

`--data-dir` defaults to the repository's `data/` directory. The full benchmark requires the original snapshot and candidate order. The sample inputs in [`data/samples/`](../data/samples/) cover only part of the required data. See the [repository data guide](../data/README.md).

| Input | Required fields or use |
| --- | --- |
| `embeddings_cache.npz` | Candidate arrays `names` and `crate_ids` in the original order. Only these two arrays are read. |
| `deprecated_pairs.csv` | `name` and `replacement`. Pairs are deduplicated and filtered to distinct endpoints in the candidate index. |
| `crate_function_conclude.csv` | `crate_id` and functional metadata for the text representations. |
| `versions.csv` | `id` and `crate_id` for the migration history. |
| `dependencies.csv` | `version_id` and `crate_id` for version dependency sets. |
| `default_versions.csv` | `version_id` and `crate_id` for the default-release dependency matrix. |
| `crates_categories.csv`, `crates_keywords.csv`, `crate_owners.csv` | `crate_id` paired with `category_id`, `keyword_id`, or `owner_id`, respectively. |

Select a subset with `--models`, for example `python baselines/run_all.py --models rgcn han --data-dir /path/to/rust-snapshot`. For model-specific parameters, call the corresponding `*_baseline.py` or `graph_baselines.py` with `--help`.

Each run writes a per-pair prediction CSV and a metric summary JSON to `baselines/results/` by default. Derived data are cached under `baselines/artifacts/`. Use separate `--artifact-dir` paths for different input snapshots because dependency caches are local to a snapshot. Both generated directories are Git-ignored. The archived evaluation uses CPU training for DeepLib and the graph encoders.

## Implementations and settings

- **MigrationHelper** mines dependency removal/addition evidence from release histories with a three-release lookback. The ranking incorporates rule support, dependency co-occurrence, release distance and 64-dimensional hashed TF-IDF functional similarity. Commit-message support is neutral and functional similarity approximates API support. [Paper](https://doi.org/10.1109/SANER50967.2021.00016) · [Author implementation](https://github.com/hehao98/MigrationHelper)
- **XLibRec** replaces the original Libraries.io and Stack Overflow channels with functional description, API intent and usage fields in the Rust snapshot. Each channel uses hashed TF-IDF with `2^18` bins and cosine similarity. The three similarities have weights `0.5`, `0.3` and `0.2`. [Paper](https://doi.org/10.1109/SANER53432.2022.00109) · [Author implementation](https://github.com/Kawser-nerd/XLibRec)
- **CrossRec** represents each query as a singleton dependency set and compares it against default-release dependency sets using IDF-weighted cosine similarity. Up to ten nearest projects vote for candidates in proportion to their similarity. [Paper](https://doi.org/10.1016/j.jss.2019.110460) · [Author implementation](https://github.com/crossminer/CrossRec)
- **DeepLib** adapts the original same-library version upgrade task to cross-crate ranking. A single-layer LSTM encodes the three functional metadata channels. The input, hidden and output dimensions are `32`, `48` and `32`. The model uses five source-crate-grouped folds and reports held-out rankings. It trains for 60 epochs per fold using a batch size of 128, Adam with a learning rate of `0.002`, 32 sampled candidates per positive example, a margin of `0.2` in the ranking loss, and a base seed of `20261029`. [Paper](https://doi.org/10.1016/j.eswa.2022.117267) · [Author artifact](https://codeocean.com/capsule/8397858/tree/v1)
- **R-GCN** applies one relation-specific convolution to pre-aggregated neighborhood features and combines that result with a self transformation. [Paper](https://doi.org/10.1007/978-3-319-93417-4_38)
- **HAN** applies semantic attention to the same pre-aggregated relation views and a node's own features. [Paper](https://doi.org/10.1145/3308558.3313562)

R-GCN and HAN share five graph relations (dependency, co-usage, category, keyword and owner), 64-dimensional hashed TF-IDF attributes and 32-dimensional output embeddings. They share the same 120,281 sampled positive edges (at most 30,000 per relation), with one uniformly sampled node per positive edge for the negative term. Both train for two epochs on a dot-product link objective using AdamW, learning rate `0.003`, weight decay `0.0001`, batch size 4096 and seed `20251030`. The deprecated-to-replacement labels are used only for evaluation in the graph runs. The published scores describe these Rust adaptations at the stated settings.
