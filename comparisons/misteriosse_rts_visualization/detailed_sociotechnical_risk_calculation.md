# Detailed Calculation of Schueller–Wachs Socio-Technical Risk and the Adapted RTS

## 1. Purpose of the model

Schueller and Wachs model an open-source ecosystem as two connected networks:

1. a **social network**, linking developers to the libraries to which they
   contribute; and
2. a **technical network**, linking libraries to their upstream dependencies.

The main idea is that a library can become less functional when an important
developer leaves, when upstream dependencies fail, or when both events interact.
A developer may contribute to multiple libraries, so one departure can create
correlated failures in several places. Those failures can then propagate through
the dependency network.

The original publication defines a package's Risk Transmission Score (RTS) as
the reduction in total ecosystem risk obtained by counterfactually protecting,
or "immunizing," that package against failure:

\[
RTS_i = G-G^{(i)},
\]

where \(G\) is baseline systemic risk and \(G^{(i)}\) is systemic risk when
package \(i\) is forced to remain functional.

## 2. Local analysis population and time window

The adapted experiment uses:

- cutoff: **2025-11-30 23:59:59 UTC**;
- contribution and download window: **2024-12-01 through 2025-11-30**;
- 26,343 packages;
- 18,740 developers;
- 35,855 nonzero package–developer relationships; and
- 87,247 internal dependency edges.

Packages without an eligible non-bot GitHub PushEvent contributor during the
window are excluded because the model requires a social contribution vector.

## 3. Notation

Let:

- \(n\) be the number of packages;
- \(m\) be the number of developers;
- \(C\in\mathbb{R}^{n\times m}\) be the package–developer contribution-share
  matrix;
- \(P\in\mathbb{R}^{n\times n}\) be the row-normalized dependency matrix;
- \(w\in\mathbb{R}^{n}\) be normalized download weights;
- \(F^{(j,t)}\in[0,1]^n\) be package failure probabilities at iteration \(t\)
  after developer \(j\) is removed;
- \(\alpha=0.5\) be the developer-loss exponent; and
- \(\beta=0.5\) be the dependency-failure exponent.

The equal exponents reproduce the paper's Cobb–Douglas specification, in which
social and technical functionality are complementary and imperfect substitutes.

## 4. Constructing the social contribution matrix

### 4.1 Contributor observations

For every GitHub PushEvent in the 12-month window, the implementation records:

- repository;
- actor login;
- actor type; and
- push size.

Bot actors, logins ending in `[bot]`, and conservative known-bot identities are
removed. The event contribution count is

\[
q_e=\max(\text{push\_size}_e,1).
\]

The lower bound of one is required because some valid PushEvents, particularly
in November 2025, contain a zero push-size field.

### 4.2 Contribution shares

For package \(i\) and developer \(j\), aggregate contribution volume is

\[
q_{ij}=\sum_{e\in(i,j)}q_e.
\]

The social matrix entry is the developer's share of package contributions:

\[
C_{ij}=\frac{q_{ij}}{\sum_{h=1}^{m}q_{ih}}.
\]

Therefore, each populated row of \(C\) sums to one. If \(C_{ij}=0.70\), removing
developer \(j\) removes 70% of the observed contribution capacity of package
\(i\). If multiple crates map to the same repository, the repository-level
contributor distribution is assigned to each mapped crate.

This is an adaptation of the paper: the publication uses disambiguated Git
commit authors, whereas the local experiment uses GH Archive PushEvent actor
logins as contributor identities.

## 5. Constructing the technical dependency matrix

For each package, the implementation selects the latest non-yanked version that
existed at the cutoff. Only normal dependencies (`kind = 0`) are retained, and
both the depending package and dependency must be in the 26,343-package common
universe.

If package \(i\) depends directly on package \(k\), define the unnormalized edge
as \(A_{ik}=1\). Let \(d_i=\sum_k A_{ik}\) be the number of retained direct
dependencies of package \(i\). The row-normalized dependency matrix is

\[
P_{ik}=
\begin{cases}
1/d_i,&\text{if package }i\text{ depends on }k,\\
0,&\text{otherwise.}
\end{cases}
\]

Thus, \((PF)_i\) is the average failure probability among package \(i\)'s
observed direct dependencies. Packages without retained dependencies have a
zero row and therefore no dependency-induced failure.

## 6. Constructing download weights

Downloads are summed over all mapped versions of each package during the same
12-month window. Let \(dl_i\) be package \(i\)'s download count. The normalized
weight is

\[
w_i=\frac{dl_i}{\sum_{h=1}^{n}dl_h}.
\]

The weights sum to one. Consequently, a download-weighted failure score can be
interpreted as the expected exposure of a randomly selected ecosystem download.

## 7. Exact developer-removal cascade

The model evaluates one scenario for every developer \(j\). In scenario \(j\),
only that developer is removed; every other developer remains active.

### 7.1 Initialization

All packages initially have zero failure probability:

\[
F^{(j,0)}_i=0.
\]

### 7.2 Dependency failure exposure

At iteration \(t\), package \(i\)'s dependency exposure is

\[
D^{(j,t)}_i=operatorname{clip}\left(
\sum_{k=1}^{n}P_{ik}F^{(j,t)}_k,0,1
\right).
\]

### 7.3 Cobb–Douglas update

The fraction of social functionality remaining after developer \(j\) leaves is
\(1-C_{ij}\). The fraction of technical functionality remaining is
\(1-D^{(j,t)}_i\). Package failure is updated as

\[
F^{(j,t+1)}_i
=1-
\left(1-C_{ij}\right)^{\alpha}
\left(1-D^{(j,t)}_i\right)^{\beta},
\]

with \(\alpha=\beta=0.5\). Equivalently,

\[
F^{(j,t+1)}_i
=1-sqrt{1-C_{ij}}\sqrt{1-D^{(j,t)}_i}.
\]

The multiplicative form means that strong technical health cannot completely
replace lost social capacity, and strong social capacity cannot completely
replace failed dependencies.

### 7.4 Convergence

The update is repeated for at most 50 iterations and stops early when

\[
\max_i\left|F^{(j,t+1)}_i-F^{(j,t)}_i\right|<10^{-12}.
\]

All 18,740 developer-removal scenarios are evaluated. They are processed in
batches of 64 for computational efficiency, but batching does not alter the
calculation.

## 8. Worked failure example

Suppose developer \(j\) supplies 70% of package \(i\)'s contributions, so
\(C_{ij}=0.70\). At the first iteration, dependency failure is zero:

\[
F^{(j,1)}_i=1-\sqrt{0.30}\sqrt{1}=0.4523.
\]

Now suppose the average failure probability of its dependencies becomes 0.20.
At the next iteration:

\[
F^{(j,2)}_i=1-\sqrt{0.30}\sqrt{0.80}=0.5101.
\]

The example illustrates amplification: the same developer departure produces a
larger package failure probability when upstream dependencies are also impaired.

## 9. Baseline systemic risk

After convergence, the risk of developer-removal scenario \(j\) is

\[
R_j=\sum_{i=1}^{n}w_iF^{(j,\infty)}_i.
\]

The global baseline systemic risk is the sum over all developer-removal
scenarios:

\[
G=\sum_{j=1}^{m}R_j
=\sum_{j=1}^{m}\sum_{i=1}^{n}w_iF^{(j,\infty)}_i.
\]

The observed local baseline is

\[
G=1.3214650865.
\]

This value can exceed one because it sums risk across 18,740 separate
counterfactual developer-removal scenarios; it is not the failure probability
of one simultaneous event.

Define each package's baseline failure mass as

\[
b_i=\sum_{j=1}^{m}F^{(j,\infty)}_i.
\]

This measures how much failure package \(i\) accumulates across all individual
developer-removal scenarios before weighting its downstream influence.

## 10. Exact paper RTS calculation

For the exact RTS of package \(i\), rerun every developer-removal cascade while
forcing package \(i\)'s failure probability to zero after every iteration:

\[
F^{(j,t)}_i=0\quad\text{for all }j,t.
\]

Let the resulting global risk be \(G^{(i)}\). The package's exact Risk
Transmission Score is

\[
RTS_i^{\mathrm{exact}}=G-G^{(i)}.
\]

A large value means that protecting package \(i\) blocks substantial direct and
downstream download-weighted failure across many developer-removal scenarios.

For 26,343 packages, the exact method requires 26,343 complete reruns of all
18,740 developer scenarios. The local benchmark estimated approximately 75.7
serial days for the full exact calculation.

## 11. First-order RTS used in the comparison

To make the full comparison tractable, the implementation retains the complete
nonlinear baseline cascade above, but linearizes the marginal downstream effect
of package immunization.

### 11.1 Downstream multiplier

Set

\[
J=\beta P=0.5P.
\]

Initialize the multiplier with direct download exposure:

\[
m^{(0)}=w.
\]

Then iterate

\[
m^{(t+1)}=w+J^Tm^{(t)}
=w+0.5P^Tm^{(t)}.
\]

At convergence,

\[
m
=w+J^Tw+(J^T)^2w+(J^T)^3w+\cdots.
\]

The terms have a useful interpretation:

- \(w\): the package's direct download exposure;
- \(J^Tw\): exposure among direct downstream dependents;
- \((J^T)^2w\): exposure two dependency steps downstream; and
- subsequent terms: increasingly distant downstream exposure.

The factor 0.5 attenuates influence at each dependency step. In the observed
network, the multiplier converged after 16 iterations with a maximum final
change of approximately \(1.64\times10^{-14}\).

### 11.2 Approximate package RTS

The adapted first-order score is

\[
RTS_i^{(1)}=b_i m_i.
\]

That is,

\[
\boxed{
RTS_i^{(1)}
=
\underbrace{\sum_jF^{(j,\infty)}_i}_{\text{baseline failure mass}}
\times
\underbrace{\left[w+0.5P^Tw+(0.5P^T)^2w+\cdots\right]_i}_{\text{downstream download multiplier}}
}
\]

A package receives a high adapted RTS when both conditions hold:

1. it becomes vulnerable under many or important developer-removal scenarios;
   and
2. its failure can affect substantial direct or downstream download exposure.

## 12. What the first-order approximation omits

The approximation does not rerun the nonlinear fixed point after each package
is immunized. It therefore simplifies:

- changes in the Cobb–Douglas interaction between social and technical inputs;
- saturation caused by clipping failure exposure to the interval [0,1];
- overlap between multiple dependency paths;
- package-specific changes to the converged cascade; and
- higher-order nonlinear effects of removing a failure conduit.

It should therefore be called **adapted first-order RTS**, not exact RTS.

Two packages were checked against exact immunization calculations. The
first-order score agreed with the exact calculation for `a-gpt`; for `hashbrown`,
the approximation was 8.95% below the exact value. Two cases are useful as a
sanity check but are not enough to characterize approximation error across the
full distribution.

## 13. Relationship with the proposed metric

On the common 26,343-package sample:

| Proposed score compared with adapted RTS | Spearman rho | Pearson r | Kendall tau-b | Top-decile overlap |
|---|---:|---:|---:|---:|
| Criticality + maintenance + irreplaceability | 0.0556 | -0.0746 | 0.0393 | 184 packages (7.0%) |
| Criticality + maintenance | 0.1900 | -0.0463 | 0.1330 | 280 packages (10.6%) |

Component-level Spearman correlations with adapted RTS are:

| Component | Spearman rho with adapted RTS |
|---|---:|
| Criticality rank | 0.8395 |
| Maintenance-risk rank | -0.3803 |
| Irreplaceability rank | -0.1761 |

Criticality aligns strongly because both criticality and RTS contain
download-related ecosystem exposure. Maintenance risk is negatively related to
RTS because many packages with high cascade exposure are large, active projects.
Irreplaceability also represents a construct not explicitly modeled by RTS.

Consequently, RTS and the proposed metric should be treated as complementary:

- RTS estimates **systemic cascade impact** under developer departure;
- maintenance prediction estimates **likelihood of future maintenance**; and
- replaceability estimates **difficulty of recovery or substitution**.

## 14. Reproducibility files

- Exact cascade and exact-immunization implementation:
  `../../code/compare_misteriosse_rts.py`
- Scalable first-order package calculation:
  `../../code/compute_misteriosse_rts_first_order.py`
- Prepared matrices and results:
  `../../result/misteriosse_rts/`
- Original authors' replication scripts:
  `../../external/misteriosse/`

## 15. Primary sources

- Schueller, W., and Wachs, J. (2024). *Modeling interconnected
  social and technical risks in open source software ecosystems*.
  Collective Intelligence, 3(1), 1–16.
  https://doi.org/10.1177/26339137241231912
- Published open-access paper:
  https://real.mtak.hu/188581/1/schueller-wachs-2024-modeling-interconnected-social-and-technical-risks-in-open-source-software-ecosystems.pdf
- Authors' replication repository:
  https://github.com/wschuell/misteriosse
- RepoDepo data-processing library:
  https://github.com/wschuell/repodepo
