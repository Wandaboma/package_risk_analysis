# Comparison of the Proposed Metric with Adapted RTS Under Two Score Specifications

## Executive summary

This report compares the adapted first-order RTS score derived from Schueller and
Wachs with two versions of the proposed package-risk metric:

1. **Three-dimensional specification:** criticality, maintenance risk, and
   irreplaceability.
2. **Two-dimensional specification:** criticality and maintenance risk only.

Both comparisons use the identical set of 26,343 Rust packages. Removing the
irreplaceability dimension increases the Spearman rank correlation with adapted
RTS from 0.0556 to 0.1900. The top-decile overlap increases from 184 to 280
packages. The association is therefore stronger under the two-dimensional
specification, but it remains weak and should not be interpreted as close
agreement between the two methods.

## 1. Data and common comparison sample

The comparison uses packages satisfying all of the following conditions:

- a valid proposed-metric score;
- a GitHub repository present in the supplied project list;
- at least one eligible non-bot GitHub PushEvent contributor during the
  December 2024--November 2025 activity window; and
- sufficient inputs for the adapted RTS calculation.

This produces a common paired sample of **26,343 packages**. The same RTS score
and package sample are used in both analyses, so the change in correlation is
caused only by changing the dimensions included in the proposed metric.

The RTS implementation is the saved **first-order adapted approximation**, not
an exact full-package vaccination calculation. It combines developer-failure
mass with a downstream download-weighted dependency multiplier.

## 2. Score construction

All component ranks were calculated in the original 48,529-package metric
cohort before selecting the common RTS sample. Higher component ranks represent
higher risk or importance.

### 2.1 Three-dimensional score

The original proposed score is the normalized geometric mean of criticality,
maintenance-risk, and irreplaceability ranks:

\[
S_{CMR}=\operatorname{MinMax}\left[
\left(R_C R_M R_R\right)^{1/3}
\right],
\]

where \(R_C\) is the criticality rank, \(R_M\) is the maintenance-risk rank,
and \(R_R\) is the irreplaceability rank.

### 2.2 Two-dimensional score

The reduced score removes the irreplaceability term while retaining the same
rank-based geometric aggregation:

\[
S_{CM}=\operatorname{MinMax}\left[
\left(R_C R_M\right)^{1/2}
\right].
\]

Maintenance risk is oriented so that a lower predicted activity probability
produces a higher maintenance-risk rank.

## 3. Main results

| Statistic | Criticality + maintenance + irreplaceability | Criticality + maintenance | Change |
|---|---:|---:|---:|
| Packages | 26,343 | 26,343 | 0 |
| Spearman rho | 0.0556 | 0.1900 | +0.1345 |
| Spearman p-value | 1.78e-19 | 1.05e-212 | -- |
| Pearson r, raw scores | -0.0746 | -0.0463 | +0.0283 |
| Kendall tau-b | 0.0393 | 0.1330 | +0.0937 |
| Common top-decile packages | 184 | 280 | +96 |
| Top-decile overlap rate | 7.0% | 10.6% | +3.6 percentage points |

The two-dimensional Spearman coefficient is approximately 3.4 times the
three-dimensional coefficient in magnitude. Nevertheless, 0.190 still
represents a weak rank association. Statistical significance is expected with
more than 26,000 observations and does not imply a large effect.

The two proposed-score specifications are themselves strongly, but not
perfectly, related (Spearman rho = 0.776). Removing irreplaceability therefore
retains much of the original ordering while producing meaningful rank changes.

## 4. Top-risk agreement

Each top decile contains 2,635 packages.

- Under the three-dimensional specification, only **184 packages (7.0%)** are
  also in the RTS top decile.
- Under the two-dimensional specification, **280 packages (10.6%)** are also
  in the RTS top decile.

For two independent top-decile rankings, the expected intersection is about
264 packages, or 10% of either top decile. The three-dimensional overlap is
below that reference, whereas the two-dimensional overlap is only slightly
above it. Thus, even after removing irreplaceability, the highest-risk package
lists remain substantially different.

## 5. Component-level explanation

The component correlations with adapted RTS explain why the two-dimensional
score produces greater agreement:

| Proposed-metric component | Spearman correlation with adapted RTS |
|---|---:|
| Criticality rank | 0.8395 |
| Maintenance-risk rank | -0.3803 |
| Irreplaceability rank | -0.1761 |

Criticality aligns strongly with RTS, while maintenance risk and
irreplaceability are negatively associated with it. Consequently, combining
all three dimensions offsets much of the positive criticality relationship.
Removing irreplaceability eliminates one negatively aligned component and
raises the overall correlation from 0.0556 to 0.1900. Maintenance risk remains
negatively aligned, which helps explain why the two-dimensional correlation is
still weak.

The strong criticality--RTS relationship should not be treated as independent
validation. The criticality measure includes download-related ecosystem
importance, while adapted RTS also uses downstream download weights. Their
shared reliance on ecosystem exposure mechanically contributes to their high
correlation.

## 6. Distributional considerations

Adapted RTS is extremely right-skewed, with skewness of approximately 25.4.
Its 99th percentile is nearly 13,000 times its median. The proposed scores are
much more broadly distributed after normalization. For this reason, raw
Pearson correlations are sensitive to a small number of extreme RTS values and
are negative for both specifications.

Spearman correlation is the primary comparison because it evaluates agreement
in package ordering and is invariant to the large scale difference. The
rank-density plots likewise use percentile ranks rather than raw RTS values.

## 7. Interpretation

The two methods should not be described as interchangeable measures of one
latent risk quantity.

- **Adapted RTS** emphasizes the potential cascade impact associated with
  developer loss, dependency propagation, and downstream download exposure.
- **The proposed metric** additionally prioritizes packages likely to become
  inactive and packages that are difficult to replace.

A large and actively maintained package can therefore have high RTS because
its failure would have extensive consequences, yet have a lower proposed score
because its maintenance outlook is strong. Conversely, a small but inactive
and irreplaceable package can receive a high proposed score without producing
a large RTS cascade.

The increase from rho = 0.0556 to rho = 0.1900 shows that irreplaceability is an
important source of divergence. It does not show that irreplaceability should
be removed from the proposed metric. Whether the dimension belongs in the
metric is a construct-definition question: it should remain if the intended
construct explicitly includes difficulty of substitution.

## 8. Limitations

1. The RTS values are based on an adapted first-order approximation.
2. The common sample excludes packages without eligible human PushEvent
   activity during the selected 12-month window and may overrepresent actively
   developed packages.
3. The very large sample makes very small correlations statistically
   significant.
4. Shared download-related inputs make the criticality--RTS component
   correlation partly mechanical.
5. The comparison establishes agreement or disagreement between rankings; it
   does not establish which score is more valid. The available matched
   future-CVSS sample contains only 38 packages and is underpowered for that
   purpose.

## 9. Conclusion

Restricting the proposed metric to criticality and maintenance increases its
rank correlation with adapted RTS, but the resulting association remains weak.
The two-dimensional specification also increases top-decile agreement from
7.0% to 10.6%. Component analysis shows that the improvement occurs because
criticality is strongly positively associated with RTS, whereas maintenance
risk and irreplaceability are negatively associated with it.

The results support presenting adapted RTS and the proposed metric as
complementary perspectives. RTS captures cascade exposure, while the proposed
metric captures a broader concept that includes maintenance prospects and the
difficulty of replacing a package.

## 10. Suggested manuscript text

> We compared the adapted first-order RTS ranking with two specifications of
> our metric using the same 26,343 packages. The complete specification,
> combining criticality, maintenance risk, and irreplaceability, exhibited a
> negligible rank association with RTS (Spearman rho = 0.056). When the
> irreplaceability dimension was excluded, the correlation increased to rho =
> 0.190, although the relationship remained weak. Top-decile overlap similarly
> increased from 184 packages (7.0%) to 280 packages (10.6%). Component-level
> analysis showed that criticality was strongly positively associated with RTS
> (rho = 0.840), whereas maintenance risk (rho = -0.380) and
> irreplaceability (rho = -0.176) were negatively associated. This pattern is
> consistent with the different constructs represented by the metrics: RTS
> emphasizes downstream cascade exposure, while our metric additionally
> incorporates future maintenance risk and difficulty of substitution.

## Figures

### Figure 1. Complete three-dimensional metric versus adapted RTS

![Three-dimensional proposed metric versus adapted RTS](results/our_metric_vs_adapted_rts_spearman.png)

### Figure 2. Criticality and maintenance versus adapted RTS

![Two-dimensional criticality-maintenance metric versus adapted RTS](results/criticality_maintenance_vs_adapted_rts_spearman.png)
