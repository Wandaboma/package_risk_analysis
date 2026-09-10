# Scholtes-inspired maintenance baseline versus Mamba

The positive class in this table is **maintained**, defined by the existing future `maintainer_response` label. The Scholtes-inspired rule predicts the complementary inactive class when `days_since_last_commit >= 295`.

| Method | Precision | Recall | F1 | Balanced accuracy | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Scholtes-inspired 295-day rule | 0.3845 | 0.8594 | 0.5313 | 0.7493 | 0.8506 | 0.6846 |
| Mamba (saved reviewer experiment) | 0.7832 | 0.5912 | 0.6738 | 0.7741 | 0.8980 | 0.7729 |

Test repositories: 12,561; maintained: 2,610; inactive: 9,951.

## Interpretation

The threshold is an informative but deliberately narrow baseline. Relative to it, Mamba changes F1 by +0.1425, balanced accuracy by +0.0249, ROC-AUC by +0.0474, and PR-AUC by +0.0883.

## Methodological qualification

Scholtes, Mavrodiev, and Schweitzer used 295 days to operationalize whether an individual developer remained an active team member, based on the empirical distribution of consecutive commits. Applying the same duration to an entire package is therefore an adaptation, not a direct reproduction of their outcome.

Here, `days_since_last_commit` is measured from the most recent repository `PushEvent` before 2026-04-01. A PushEvent is an observable proxy for a commit arrival, not the commit author's internal Git timestamp. Repositories with no observed push since archive coverage began on 2023-01-01 are known to exceed 295 days and are included in the threshold evaluation; their continuous scores are right-censored at the coverage duration.

Primary source: Scholtes, Mavrodiev, and Schweitzer (2016), *From Aristotle to Ringelmann*, Empirical Software Engineering, https://doi.org/10.1007/s10664-015-9406-4.
