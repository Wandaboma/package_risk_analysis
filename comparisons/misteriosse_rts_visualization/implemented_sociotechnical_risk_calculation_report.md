# Detailed Method Report: Calculation of Socio-Technical Risk in Our Implemented Experiment

## 1. Purpose and scope

This report documents exactly how the experiment implements the socio-technical
risk framework introduced by William Schueller and Johannes Wachs in
*Modeling Interconnected Social and Technical Risks in Open Source Software
Ecosystems* (2024).

The original framework represents an open-source ecosystem as two interconnected
networks:

1. a **social network** linking developers to the packages to which they
   contribute; and
2. a **technical network** linking packages to their upstream dependencies.

The central idea is that package failure risk can arise through either layer.
Removing a developer reduces the maintenance capacity of every package to which
that developer contributes. Those initial package failures can then propagate
through dependency links. The original paper evaluates package importance by
counterfactually protecting, or “immunizing,” each package and measuring the
resulting reduction in ecosystem-wide risk.

Our experiment implements the original developer-removal cascade equation
directly. To make calculation feasible for 26,343 packages, it approximates the
package-by-package immunization effect using a first-order downstream multiplier.
The resulting package score must therefore be called an **adapted first-order
Risk Transmission Score (RTS)** rather than an exact replication of RTS.

Primary reference:

- Schueller, W., and Wachs, J. (2024). *Modeling interconnected social and
  technical risks in open source software ecosystems*. Collective Intelligence,
  3(1), 1–16. https://doi.org/10.1177/26339137241231912
- Published open-access manuscript:
  https://real.mtak.hu/188581/1/schueller-wachs-2024-modeling-interconnected-social-and-technical-risks-in-open-source-software-ecosystems.pdf
- Authors’ replication repository: https://github.com/wschuell/misteriosse

## 2. Analysis time window and package universe

The experiment uses the following temporal design:

- **Contribution and download window:** 1 December 2024 through 30 November
  2025, represented by the stored cutoff
  `2025-12-01T07:59:59.999999+08:00`.
- **Dependency snapshot:** the latest non-yanked version available at the
  cutoff.
- **Package ecosystem:** Rust crates with a proposed-metric score, a valid
  GitHub repository, membership in `project_list.json`, and at least one
  eligible human PushEvent contributor during the activity window.

The initial proposed-score file contains 48,529 packages. All 48,529 are mapped
to valid GitHub repositories and are present in the supplied project list. The
socio-technical model requires an observable contributor distribution, so
22,186 packages without eligible human PushEvent activity are excluded. The
final calculation contains:

| Quantity | Count |
|---|---:|
| Packages | 26,343 |
| Developers | 18,740 |
| Nonzero package–developer links | 35,855 |
| Direct dependency edges | 87,247 |

No additional package is removed merely because it has no within-universe
dependency edge or no recorded downloads. Such packages remain in the matrices
with an empty dependency row or zero download weight.

## 3. Input construction

Let:

- \(i=1,\ldots,N\) index packages;
- \(j=1,\ldots,M\) index developers; and
- \(k\) index an upstream dependency of package \(i\).

In the implemented experiment, \(N=26{,}343\) and \(M=18{,}740\).

### 3.1 Social contribution matrix

Contributor activity is extracted from GitHub Archive parquet files. Only
`PushEvent` records during the activity window are used.

For every PushEvent:

- the repository is matched using its normalized `github:owner/repository`
  identifier;
- the developer is identified using normalized `actor_login`;
- accounts with `actor_type == Bot`, a `[bot]` suffix, or a conservative known
  bot name are excluded; and
- the commit contribution is `max(push_size, 1)`.

The lower bound of one is required because the November 2025 archive contains
valid PushEvents whose `push_size` field is zero. It ensures that an observed
human push remains an observed contribution.

For package \(i\) and developer \(j\), let \(n_{ij}\) be the aggregated number
of commits. The contribution share is

\[
C_{ij}=\frac{n_{ij}}{\sum_{h=1}^{M}n_{ih}}.
\]

Thus, each populated package row satisfies

\[
\sum_{j=1}^{M}C_{ij}=1.
\]

The stored sparse matrix \(C\) has shape
\(26{,}343\times18{,}740\). A large value of \(C_{ij}\) means that package
\(i\) depends strongly on developer \(j\). If one developer contributes 80% of
the commits to a package, removing that developer creates a much larger initial
maintenance shock than removing a developer contributing 5%.

When several crates map to the same repository, the repository’s contributor
distribution is assigned to every mapped crate.

### 3.2 Technical dependency matrix

For every package, the experiment selects the latest version satisfying both:

1. the version was created on or before the cutoff; and
2. the version is not yanked.

Only normal dependencies (`kind == 0`) are retained. Development and build
dependencies are excluded. An edge is retained only when both the dependent
package and the upstream dependency belong to the 26,343-package comparison
universe. Self-dependencies and duplicate edges are removed.

Define \(A_{ik}=1\) when package \(i\) directly depends on package \(k\), and
zero otherwise. If package \(i\) has \(d_i\) retained upstream dependencies, the
implemented dependency matrix is

\[
P_{ik}=\frac{A_{ik}}{d_i}.
\]

Every populated row of \(P\) therefore sums to one. Multiplying \(P\) by a
vector of package failure probabilities gives, for each package, the mean
failure exposure among its observed upstream dependencies.

The orientation is important: `P[source, dependency]` is nonzero when the
source package depends on the dependency. Failure therefore propagates from an
upstream dependency to the dependent source package through \(P\mathbf{F}\).

### 3.3 Download weights

Daily downloads are summed across all versions associated with each package
during the same 12-month activity window. Negative or missing counts are set to
zero. Let \(DL_i\) denote the resulting total. The package download weight is

\[
w_i=\frac{DL_i}{\sum_{h=1}^{N}DL_h}.
\]

The weights sum to one. Packages with no observed downloads receive weight zero
but remain in the cascade network because they may transmit failures to
downloaded downstream packages.

Download weights convert package failure into ecosystem exposure: failure of a
heavily downloaded package contributes more to global risk than failure of a
package with little direct use.

## 4. Developer-removal scenarios

The experiment runs one counterfactual scenario for every developer. Scenario
\(j\) asks:

> What package failures could arise if developer \(j\) stopped contributing,
> while all other developers remained active?

The social shock to package \(i\) is its contribution share \(C_{ij}\). The
remaining social functionality is therefore

\[
1-C_{ij}.
\]

The experiment processes developer scenarios in batches of 64 for memory
efficiency. Batching does not change the mathematical result; each matrix column
still represents a separate single-developer-removal scenario.

## 5. Iterative socio-technical failure propagation

Let \(F_{ij}^{(t)}\in[0,1]\) be the failure exposure of package \(i\) at
iteration \(t\) in the scenario where developer \(j\) is removed.

All packages initially function:

\[
F_{ij}^{(0)}=0.
\]

At each iteration, technical failure exposure is calculated as

\[
Q_{ij}^{(t)}=\sum_{k=1}^{N}P_{ik}F_{kj}^{(t)}.
\]

The next failure state combines the social shock and technical exposure using
the Cobb–Douglas form employed by Schueller and Wachs:

\[
F_{ij}^{(t+1)}
=1-
\left(1-C_{ij}\right)^{\alpha}
\left(1-Q_{ij}^{(t)}\right)^{\beta}.
\]

Our parameters are

\[
\alpha=0.5,\qquad\beta=0.5.
\]

These exponents give equal weight to the social and technical survival factors.
They also encode complementarity: package functionality depends jointly on
retained contributors and functioning dependencies.

The update is repeated for at most 50 iterations. Iteration stops earlier when

\[
\max_{i,j}\left|F_{ij}^{(t+1)}-F_{ij}^{(t)}\right|<10^{-12}.
\]

For packages without retained dependencies, \(P\)’s row is zero, so
\(Q_{ij}^{(t)}=0\), and the technical survival factor remains one.

### 5.1 Numerical interpretation

Suppose developer \(j\) is responsible for 70% of package \(i\)’s commits, and
all dependencies initially function. The first-iteration failure exposure is

\[
F_{ij}^{(1)}
=1-(1-0.70)^{0.5}(1-0)^{0.5}
\approx0.452.
\]

If the package later has average upstream failure exposure
\(Q_{ij}=0.36\), then

\[
F_{ij}
=1-(0.30)^{0.5}(0.64)^{0.5}
\approx0.562.
\]

The example illustrates interaction between the layers: the same developer
loss creates more risk when upstream dependencies are also impaired.

## 6. Baseline ecosystem risk

After convergence, define the failure mass of package \(i\) across all
single-developer-removal scenarios as

\[
M_i=\sum_{j=1}^{M}F_{ij}^{(\mathrm{final})}.
\]

The download-weighted impact of scenario \(j\) is

\[
I_j=\sum_{i=1}^{N}w_iF_{ij}^{(\mathrm{final})}.
\]

The baseline global systemic risk is

\[
G=\sum_{j=1}^{M}I_j
=\sum_{i=1}^{N}w_iM_i.
\]

The computed value is

\[
G=1.3214650865.
\]

This value can exceed one because it is a sum across 18,740 separate
developer-removal counterfactuals. It is not the probability that the whole
ecosystem fails in one real-world event. It is an aggregate stress-test measure
of download-weighted exposure across all individual developer-removal
scenarios.

## 7. Exact package RTS in the original framework

In the paper’s exact package-level calculation, package \(i\) is immunized by
forcing its failure exposure to zero at every cascade iteration:

\[
F_{ij}^{(t)}=0\quad\text{for the immunized package }i.
\]

All developer-removal cascades are then rerun, producing the protected global
risk \(G_i\). Exact Risk Transmission Score is

\[
RTS_i=G-G_i.
\]

A high RTS means that protecting package \(i\) prevents substantial direct and
downstream download-weighted failure exposure. RTS therefore measures a
package’s potential role as a conduit or amplifier of ecosystem risk; it is not
simply the package’s own probability of becoming unmaintained.

## 8. First-order approximation used in our experiment

Running the exact calculation requires repeating every developer-removal
cascade for every package. A local benchmark of the baseline plus one
immunization calculation required 248.35 seconds. At 26,343 packages, the
estimated serial runtime was approximately 75.7 days.

For scalability, our final experiment keeps the baseline cascades exact but
linearizes the downstream effect of package immunization.

### 8.1 Downstream propagation operator

Let

\[
J=\beta P=0.5P.
\]

The first-order downstream download multiplier \(\mathbf{m}\) satisfies

\[
\mathbf{m}=\mathbf{w}+J^{\mathsf{T}}\mathbf{m}.
\]

It is calculated iteratively:

\[
\mathbf{m}^{(0)}=\mathbf{w},
\]

\[
\mathbf{m}^{(t+1)}
=\mathbf{w}+0.5P^{\mathsf{T}}\mathbf{m}^{(t)}.
\]

Equivalently, when the series converges,

\[
\mathbf{m}
=\left(I-0.5P^{\mathsf{T}}\right)^{-1}\mathbf{w}
=\mathbf{w}
+0.5P^{\mathsf{T}}\mathbf{w}
+\left(0.5P^{\mathsf{T}}\right)^2\mathbf{w}
+\cdots.
\]

This expansion has a direct interpretation:

- \(\mathbf{w}\) is direct download exposure;
- the second term represents one-step downstream exposure;
- the third term represents two-step downstream exposure; and
- later terms represent progressively longer dependency paths, discounted by
  the technical exponent 0.5 at every step.

The implementation permits at most 200 iterations and stops when the maximum
element-wise change is below \(10^{-13}\). In the observed network it converged
after 16 iterations, with a final maximum change of approximately
\(1.64\times10^{-14}\).

### 8.2 Adapted first-order RTS

The implemented package score is

\[
\widehat{RTS}_i=M_i m_i.
\]

Thus the score is the product of:

1. **baseline failure mass \(M_i\):** how strongly package \(i\) fails across
   all developer-removal scenarios, after applying the exact nonlinear baseline
   cascade; and
2. **downstream download multiplier \(m_i\):** how much direct and downstream
   download exposure is reachable through first-order technical propagation.

A package receives a high adapted RTS only when both quantities are large. A
package that is socially fragile but isolated from downloaded downstream
packages will not receive the same score as a socially fragile package located
on important dependency paths.

The output table stores all components:

- `rts`: \(\widehat{RTS}_i\);
- `baseline_failure_mass`: \(M_i\);
- `downstream_download_multiplier`: \(m_i\); and
- `baseline_risk`: \(G\).

## 9. Exact-versus-approximate validation

Two package-level exact checks were completed:

- `a-gpt`: the first-order approximation agreed with the exact vaccination
  calculation; and
- `hashbrown`: the first-order estimate was 8.95% below the exact RTS.

These checks show that the approximation can be close for individual packages,
but two cases are insufficient to establish a general approximation-error
bound. All results must retain the label **adapted first-order RTS
approximation**.

## 10. Results used in the previous comparison

### 10.1 Complete proposed score versus adapted RTS

The complete proposed score combines criticality, maintenance risk, and
irreplaceability. On the common 26,343-package sample:

| Statistic | Result |
|---|---:|
| Spearman correlation | 0.0556 |
| Pearson correlation | -0.0746 |
| Kendall tau-b | 0.0393 |
| Common top-decile packages | 184 of 2,635 (7.0%) |

This is a negligible rank relationship. The two methods generally prioritize
different packages.

### 10.2 Criticality and maintenance only versus adapted RTS

When the irreplaceability dimension is removed:

| Statistic | Result |
|---|---:|
| Spearman correlation | 0.1900 |
| Pearson correlation | -0.0463 |
| Kendall tau-b | 0.1330 |
| Common top-decile packages | 280 of 2,635 (10.6%) |

The rank relationship becomes stronger but remains weak.

### 10.3 Component correlations

| Component of the proposed metric | Spearman correlation with adapted RTS |
|---|---:|
| Criticality rank | 0.8395 |
| Maintenance-risk rank | -0.3803 |
| Irreplaceability rank | -0.1761 |

Criticality aligns strongly with RTS because both emphasize ecosystem exposure
and both use download-related information. This overlap is partly mechanical
and should not be presented as independent validation. Maintenance risk is
negatively related to RTS because heavily used, highly connected packages can
be actively maintained while still creating large counterfactual cascade
impact. Irreplaceability is also negatively related because substitution is not
explicitly represented in RTS.

## 11. Interpretation of the calculated socio-technical score

The adapted RTS score answers:

> Across all individual developer-loss stress tests, how much direct and
> downstream download-weighted failure exposure is associated with this
> package’s position in the contributor and dependency networks?

It does **not** directly answer:

- How likely is the package to become unmaintained in the future?
- How severe will the next vulnerability be?
- How easily can the package be replaced?
- What is the observed probability of a real developer departure?

Those questions are addressed more directly by the maintenance-prediction and
replaceability dimensions of the proposed metric. Therefore, weak correlation
between the complete proposed score and adapted RTS does not necessarily imply
that one measure is incorrect. The measures operationalize different aspects
of ecosystem risk:

- adapted RTS measures **counterfactual cascade impact**;
- maintenance prediction measures **future maintenance likelihood**;
- irreplaceability measures **difficulty of substitution**; and
- the proposed combined score integrates these distinct dimensions.

## 12. Limitations of the implemented calculation

1. **First-order package approximation.** Baseline cascades are exact relative
   to the implemented equation, but package immunization effects are
   linearized.
2. **PushEvent proxy.** GitHub PushEvents and `push_size` proxy commits; they are
   not a reconstruction of Git author-level commit histories.
3. **Contributor selection.** Packages without eligible human PushEvents in the
   12-month window are excluded, which favors observably active repositories.
4. **Equal dependency weights.** Each retained upstream dependency receives
   weight \(1/d_i\), regardless of API surface, optional features, version
   constraints, or runtime importance.
5. **Within-universe propagation.** Dependencies outside the 26,343-package
   comparison universe are omitted.
6. **Single-developer shocks.** Baseline scenarios remove one developer at a
   time and do not model correlated departures caused by the same employer,
   funding source, geography, or policy shock.
7. **Fixed exponents.** Social and technical survival factors both use exponent
   0.5; these values are assumptions rather than estimates fitted to observed
   failures.
8. **Download exposure.** Download counts measure use, but repeated automated
   downloads and mirrors may not equal the number of affected users.
9. **Sparse exact validation.** Only two exact package checks are available.
10. **No ground-truth calibration.** RTS measures modeled counterfactual impact,
    not an empirically calibrated failure probability. The original authors
    also identify ground-truth evaluation as a central limitation of the
    framework.

## 13. Reproducibility files

### Input-preparation and exact reference implementation

`D:\Research\lib risk eval\experiment\code\compare_misteriosse_rts.py`

This script constructs the package universe, contribution matrix, dependency
matrix, download weights, exact baseline cascades, and the computationally
expensive exact one-package vaccination reference calculation.

### Scalable first-order calculation

`D:\Research\lib risk eval\experiment\code\compute_misteriosse_rts_first_order.py`

This script computes all exact baseline developer-removal cascades, derives the
downstream multiplier, and writes the adapted first-order RTS values.

### Main results

`D:\Research\lib risk eval\experiment\result\misteriosse_rts\rts_scores.csv`

### Metadata

- `preparation_metadata.json`: cohort, time window, filters, and network sizes;
- `rts_metadata.json`: approximation definition, baseline risk, convergence,
  and runtime benchmark; and
- `exact_validation_cases.csv`: exact-versus-approximate spot checks.

## 14. Manuscript-ready methods description

> We implemented an adapted version of the socio-technical systemic-risk model
> proposed by Schueller and Wachs. We represented developer involvement as a
> package-by-developer matrix whose entries are each developer’s share of human
> GitHub PushEvent commits to a package during the 12 months preceding the
> cutoff. Technical relationships were represented by a row-normalized matrix
> of normal dependencies from each package’s latest non-yanked version at the
> cutoff. For every developer, we simulated their removal and initialized all
> package failure states to zero. Package failure exposure was then updated
> iteratively as one minus the product of the remaining-contributor and
> functioning-dependency shares, each raised to exponent 0.5. Iteration stopped
> at convergence or after 50 steps. We summed converged package failure exposure
> across all single-developer-removal scenarios to obtain package-level baseline
> failure mass and weighted it by normalized package downloads to calculate
> global systemic risk. Exact Risk Transmission Score requires rerunning every
> developer-removal cascade while immunizing each package in turn. Because this
> would require an estimated 75.7 serial days for 26,343 packages, we retained
> the exact nonlinear baseline cascades but approximated package immunization
> effects using the converged first-order downstream multiplier
> \(m=w+0.5P^{T}m\). The final adapted score was
> \(\widehat{RTS}_i=M_i m_i\), where \(M_i\) is package \(i\)’s summed baseline
> failure exposure and \(m_i\) is its direct and downstream download multiplier.
> We therefore report the result as an adapted first-order RTS approximation,
> rather than an exact reproduction of the authors’ package vaccination score.
