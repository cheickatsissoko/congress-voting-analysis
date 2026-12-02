# Methodology and interpretation

## Research question

How has Democratic–Republican separation in roll-call voting changed across the
97th–119th Congresses (1981–2026)? Analyze House and Senate separately. The
November 24, 2026 snapshot includes an incomplete 119th Congress and its recorded
post-election votes. A term's label uses its two main calendar years, with closing
votes in early January assigned to that same Congress.

This is descriptive analysis of voting structure. It does not identify causes of
polarization, measure public opinion, or separate ideology from party discipline.

## Data provenance and validation

For every chamber and Congress, download Voteview's votes, members, and roll-call
metadata files. `data/processed/manifest.json` records source URLs, retrieval
timestamps, SHA-256 checksums, package versions, settings, and the date cutoff.
Cached files are checksum-verified. A date cutoff filters roll calls; it does not
restore a historical version of Voteview or historical NOMINATE estimates.

Check required fields, unique keys, valid cast codes, and referential integrity.
Voteview appends presidential positions to chamber vote files, even though those
individuals appear under `President` in member metadata. Exclude those identified
presidential rows before checking legislator-key uniqueness. The 115th Congress
files include duplicate presidential positions; these are also excluded. Unmatched
legislators and duplicate legislator/roll-call keys are errors, not silently dropped.

## Vote encoding and selection

Baseline uses actual Yea (cast code 1) as +1 and actual Nay (6) as −1. Paired and
announced positions (2–5) are included only in a sensitivity specification.
Present/not-voting codes 7–9 and unobserved cells are missing choices, never Nay.
Code 0 means not a member when that vote occurred.

Participation is the number of observed Yea/Nay choices divided by nonzero,
nonmissing cast-code records. Term coverage is observed choices divided by all
roll calls represented in the vote table. Retain members with participation ≥80%
and term coverage ≥50%. Then retain roll calls observed for at least half of the
retained members, with at least one Yea and one Nay. Report counts and retained-cell
missingness for every specification. This changes the population: members serving
short periods and members frequently absent can be excluded.

Keep other parties in the embedding, but use only party codes 100 (Democratic)
and 200 (Republican) in the party-separation metric. Do not assign independents to
parties based on caucus membership. Use Voteview's member-Congress labels and IDs
as supplied; party switches complicate individual-level interpretation.

## Matrix preparation and SVD

Rows index legislators and columns index roll calls. Impute missing choices with
each roll call's mean among observed retained members, then center the columns.
The missing entries become zero residuals. That is a modeling convention, not an
assertion that nonvoters hold a centrist position. Mean imputation can shrink
incomplete records toward the center; stricter coverage is one sensitivity check.

Compute $X=U\Sigma V^T$. Member coordinates are the first two columns of
$U\Sigma$, and component energy is $\sigma_k^2/\sum_j\sigma_j^2$. For the centered
baseline this is PCA without scaling columns to unit variance, and component
energy is explained variance. More divided roll calls contribute more variation.

No party labels, names, states, or NOMINATE scores enter the SVD. Party is added
after fitting for evaluation and colors. A display-only reflection places the
Republican mean to the right along the first axis; it does not change distances
or the separation metric. The two-dimensional maps are normalized separately
to unit root-mean-square radius. Each panel has its own coordinate system.

**Member labels.** Three rankings are computed within each chamber-Congress,
separately for Democrats and Republicans, among retained members:

| Label | Rule | Interpretation |
|---|---|---|
| E: outer extreme | After orienting SVD 1 with the Republican mean to the right, lowest Democratic / highest Republican score | Outward position on one fitted voting axis |
| O: own-party outlier | Largest Euclidean distance to the member's own party centroid in SVD 1–2 | Most unusual relative to the party's average voting pattern |
| C: closest opposite | Smallest Euclidean distance to the opposing party centroid in SVD 1–2 | Greatest proximity to the opposite party's average voting pattern |

The centroid is the arithmetic mean of retained members from that party. For
both distance rankings, first center the two-dimensional chamber scores and
normalize their RMS radius to one, matching the plotting convention. Distances
use both axes; they are not nearest-neighbor distances or estimates of bill
negotiation. Rotation, reflection, translation, and common rescaling cannot
change O or C rankings. E uses the first component specifically. If the party
means on SVD 1 coincide, no outward E ranking is assigned for that group.

The overview labels rank one in every category per major party. When a member
occupies multiple categories, a combined prefix is displayed; no substitute is
chosen simply to produce a different name. Three detail figures each label the
top three per party in a single category. ICPSR ID breaks ties. Independents and
other parties remain in the embedding, but are not reassigned to a major party.

`voting_profiles.csv` stores the three rankings, names, distances, oriented scores,
participation, and term coverage for all fitted groups. `voting_extremes.csv`
retains the original top-three outward-score ranking. C indicates proximity in
recorded voting, not proven willingness to compromise. O is a relative distance
ranking, not a statistical significance claim. Missingness, the two-dimensional
approximation, and vote selection can influence every ranking.

## PCA comparison and alternative vote weighting

`pca.py` fits two PCA variants to the baseline retained rows and columns in each
of the 46 chamber–Congress datasets. Both use the same mean imputation as SVD.
Covariance PCA centers the columns without rescaling. Standardized PCA additionally
divides each nonconstant column by its sample standard deviation (ddof=1), measured
after imputation. Zero-variance columns, if supplied, remain zero after centering.
Standardization increases the relative weight of low-variance votes; it is a
sensitivity assumption, not an inherently superior analysis.

The independent solver diagonalizes the member Gram matrix `X @ X.T / (n - 1)`.
Nonzero eigenvalues equal those of the vote covariance matrix, avoiding a large
vote-by-vote allocation. Scores are the leading eigenvectors times the square root
of `(n - 1) * eigenvalue`; loadings are recovered by projection. Numerical null
values are clipped using machine precision, matrix dimension, and the largest
eigenvalue. Forming covariance squares the condition number, so this workflow
interprets only the well-resolved leading components, not the numerical tail.

Ordinary PCA is equivalent to centered SVD: eigenvalues are squared singular
values divided by `n - 1`, and member scores are `UΣ`. We compare two-dimensional
scores after orthogonal Procrustes alignment, as well as party separation and
explained-variance fractions. Failure to match within 1e-8 aborts the workflow.
Equivalence is an implementation check and must not be presented as independent
substantive validation. Repeated eigenvalues can make individual axes nonunique;
E rankings depend on the first axis, whereas O/C use two-dimensional geometry.

Both PCA variants export metrics, PC1/PC2 scores, spectra, vote loadings, E/O/C
profiles, and all four map types. PCA maps preserve equal x/y units but allow
individual panel limits to keep callouts readable; their axis limits are not
shared with the original SVD maps. `pca_svd_comparison.png` compares their separation
and explained variance over time. The original five SVD specifications remain
available; the PCA extension uses baseline selection and tests scaling separately.
PCA always centers: applying it to the uncentered SVD sensitivity would change
that model. Observed agreement and the NOMINATE party gap do not change with PCA
because retained voters and votes are fixed; PC1–NOMINATE correlation is recomputed.
The `component1_energy` and `top2_energy` columns in PCA metrics denote explained
variance fractions, preserving the existing metric schema.

PCA source checksums must match the original manifest. The PCA manifest records
that manifest's hash, reference table hashes, software versions, the cutoff, and
the maximum covariance-PCA score discrepancy. No newer votes are implicitly added.

## Party separation

For two-dimensional member scores $z_i$, restricted to Democrats and Republicans,
use the between-party / total sum-of-squares ratio:

$$\eta^2=\frac{\sum_{g\in\{D,R\}}n_g\|\bar z_g-\bar z\|^2}
{\sum_i\|z_i-\bar z\|^2}.$$

The statistic lies in [0,1] and is invariant to rotation, reflection, translation,
and common rescaling. It avoids comparing the arbitrary signs or raw scales of
independently fitted SVD axes. It measures association with party in this
embedding, not a universal amount of ideological extremism. It remains affected
by party sizes, membership, agenda, missingness, and the fraction of full-matrix
variation represented by two components. A value of 0.9 is not a statement that
90% of legislators are polarized.

Fit each Congress independently. Do not connect individual scores into ideological
trajectories or infer which party moved further from these maps alone.

## Additional diagnostics

**Observed cross-party agreement.** For every retained roll call with at least
two observed voters from each major party, calculate
$p_Dp_R+(1-p_D)(1-p_R)$ from each party's observed Yea fraction. Average across
qualifying roll calls with equal weight per roll call. This is the agreement
probability of one randomly selected observed voter from each party on that vote.
Imputed values do not enter it. Unanimous votes have been excluded, so this is not
an all-business bipartisan agreement rate.

**NOMINATE benchmark.** Report the Republican minus Democratic mean first-dimension
NOMINATE score among retained members. Also report absolute Spearman correlation
between SVD 1 and NOMINATE dimension 1. NOMINATE is derived from related voting
data and is not an independent validation dataset. A component-1 correlation
alone can miss a party direction expressed in the second component.

**Dimensionality.** Track the share of centered matrix energy in the first two
components and the complete singular spectrum. The earlier two-dimensional maps
omit more variation than the later ones, so interpret them with that diagnostic.

## Five specifications

| Specification | Difference from baseline |
|---|---|
| Baseline | Participation ≥80%; term coverage ≥50%; mean imputation and centering |
| High coverage | Participation ≥90%; term coverage ≥75% |
| Contested votes | Minority share among observed retained votes ≥5% |
| Include paired/announced | Map 1–3 to +1 and 4–6 to −1 |
| Zero, uncentered | Fill missing choices with zero and do not center |

The final specification is inspired by the older Senate encoding but retains
this project's filters; it is not an exact Weis replication. It changes both
imputation and centering, so it does not isolate either choice's effect. Different
specifications may retain different members and roll calls. A consistent endpoint
increase is evidence of robustness to these choices, not proof of robustness to
all plausible methods.

## Time coverage and uncertainty

The primary historical comparison uses completed Congresses through the 118th.
The 119th is marked in progress, with actual latest vote dates. Count post-election
roll calls after November 3, 2026, before filtering, to verify their presence.
This is not a separate estimate of a lame-duck effect. Agenda and exposure differ
between complete and incomplete terms; matched-duration or session-level analyses
would be useful extensions.

No significance tests or uncertainty intervals are claimed. Votes on the same bill
are dependent. A defensible extension would resample bill clusters, document a
fallback for unlinked roll calls, and refit preprocessing and SVD each time.
Naive independent roll-call resampling could overstate precision.

## References

- Sirovich, Lawrence (2003). *A pattern analysis of the second Rehnquist U.S.
  Supreme Court.* PNAS 100(13), 7432–7437.
  [doi:10.1073/pnas.1132164100](https://doi.org/10.1073/pnas.1132164100).
  Sirovich was affiliated with Mount Sinai; this paper concerns the Supreme Court.
- Weis, Stephen A. *Partisan Politics and the SVD: Analyzing Senate Voting Records
  with the Singular Value Decomposition.* [Original essay](https://saweis.net/svd/).
- Lewis, Jeffrey B., Keith Poole, Howard Rosenthal, Adam Boche, Aaron Rudkin, and
  Luke Sonnet (2026). *Voteview: Congressional Roll-Call Votes Database.*
  [Downloads](https://voteview.com/data),
  [vote codes](https://voteview.com/articles/data_help_votes),
  [members](https://voteview.com/articles/data_help_members),
  [parties](https://voteview.com/articles/data_help_parties),
  [polarization benchmark](https://voteview.com/articles/party_polarization).

This project contributes an implementation, audit trail, wider time coverage,
explicit summaries, and sensitivity checks. It does not claim the original SVD
idea or grant new rights to the upstream data.
