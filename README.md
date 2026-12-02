# Congress in two dimensions

**US congressional polarization with SVD/PCA, 1981–2026, and a Senate SVM vote-prediction pilot.**

Can a model that sees only roll-call votes recover party structure? How has that
structure changed over time? This project analyzes the House and Senate separately
across 23 Congresses using public Voteview data, singular value decomposition,
explicit data-quality checks, five SVD preprocessing specifications, and covariance
and standardized PCA comparisons.

![Congressional party separation and voting agreement](reports/figures/polarization_over_time.png)

## Findings

Among completed terms, the baseline results show substantially greater party
separation in 2023–2024 than in 1981–1982. The increase is not monotonic.

| Chamber | Term | Party separation¹ | Cross-party agreement² | Variation captured by two components |
|---|---|---:|---:|---:|
| House | 1981–1982 | 0.573 | 61.3% | 37.4% |
| House | 2023–2024 | 0.919 | 28.5% | 80.6% |
| House | 2025–2026, ongoing | 0.958 | 26.7% | 85.5% |
| Senate | 1981–1982 | 0.662 | 51.0% | 42.8% |
| Senate | 2023–2024 | 0.906 | 24.2% | 79.6% |
| Senate | 2025–2026, ongoing | 0.970 | 11.1% | 87.4% |

¹ Fraction of two-dimensional D/R score variation lying between the party
centroids. A value of 0.9 does **not** mean 90% of members are polarized.
² Observed agreement averaged over retained non-unanimous roll calls; not an
agreement rate across all congressional business.

The completed-term increase survives all five specifications in both chambers.
Two dimensions also capture more of the voting variation in recent terms. This
supports describing a stronger party structure in recorded voting, while leaving
the roles of ideology, party discipline, and agenda selection unresolved.

## Senate prediction pilot

The project now includes a general model that conditions predictions on a senator's
historical PCA position and the bill description, plus exact SVM and kernel-cluster
experiments that reconstruct hidden member votes. The maps use only votes through
May 6, 2025; subsequent legislative votes are split chronologically, with repeated
bill IDs purged across windows. The US source snapshot remains November 24, 2026.

The validation-selected PCA/context RBF model reaches **76.7% pooled balanced
accuracy on 48 later roll calls** (4,560 observed choices), versus **75.1%** for
the same-family party/context kernel baseline. This single exploratory split does not
establish statistical superiority. The four illustrative hidden-member examples
perform no better than a revealed party-majority rule.

![Later-roll-call prediction comparison](reports/figures/senate_prediction_comparison.png)

- [Executed Senate prediction notebook](notebooks/03_senate_vote_prediction.ipynb)
- [Prediction HTML report](reports/senate_vote_prediction.html)
- [Prediction methodology and caveats](docs/prediction.md)
- [OECD feasibility and actual Swedish source audit](docs/oecd-feasibility.md)

Policy panels condition on **specific motions**, not a generic pro/anti-policy
stance. Current test data contain two healthcare-tagged and six military-action-tagged
votes; gun and policing test panels have no tagged observations. The topic screen
is provisional. Healthcare is broader than universal healthcare. Published motion
descriptions are retrospective, so this is not a verified real-time forecast.

Rebuild with `python -m congress_svd.prediction`, then execute the third notebook.
The cached source data are required for fitting; readers can inspect all published
figures and tables without them. The main SVD/PCA pipeline does not automatically
retrain this separate prediction pilot.

## Current-senator issue tracker

[Open the interactive report](reports/senator_issue_tracker.html) — download the HTML
file and open it in a browser; GitHub's code preview does not run its controls.
[Executed evidence notebook](notebooks/04_current_senator_issue_tracker.ipynb) ·
[Methods and issue definitions](docs/senator-tracker.md)

Follow the **current serving Senate roster** across 14 policy areas, with
senator/issue/time filters, source-linked motions, reviewed historical examples,
coverage counts, historical party departures and a browser-local follow list.
The report distinguishes direct substantive candidates from procedure, nominations
and nonbinding signals. Raw Yea percentages are not interpreted as issue support.

Roster checked **December 2, 2026**; a fresh Voteview download still ends on
**November 20**. Kevin Hern is listed by the Senate but has no matched Senate record
in these files. No predecessor's votes are assigned to a successor. Historical
coverage begins in 2009; five illustrative motions have reviewed policy direction.

The original prediction pilot used **215 roll calls / 21,064 observed choices for
training**, 80 / 7,754 for validation and 48 / 4,560 for testing, plus 234 earlier
roll calls for the PCA map. This tracker adds an evidence and eligibility audit;
it does not claim a validated 14-issue prediction model. Under the stricter screen,
current cannabis and marriage-equality coverage is empty. The 2022 Respect for
Marriage Act still provides a dated individual voting record for many current
senators. Missing records are not opposition.

![Current issue evidence coverage](reports/figures/senate_issue_coverage.png)

To refresh this separate tracker snapshot:

```bash
python -m congress_svd.issue_tracker --as-of 2026-12-02 --refresh
```

Use the actual new retrieval date for future refreshes. This implementation is
scoped to the 119th Congress. It does not schedule alerts or automatic monitoring.

## Open the analysis

- [Executed PCA notebook](notebooks/02_pca_comparison.ipynb) and
  [PCA HTML report](reports/pca_comparison.html): independent PCA calculation,
  comparison with SVD, standardized-vote sensitivity, and all three member labels.
- [Executed Jupyter notebook](notebooks/01_congress_polarization.ipynb): walkthrough,
  data audit, matrix construction, maps, sensitivity analysis, and interpretation.
- [HTML report](reports/congress_polarization.html): download and open in a browser;
  no Python installation needed. GitHub itself displays HTML as source.
- [Methodology and references](docs/methodology.md): exact definitions and limitations.
- [Results table](data/processed/metrics.csv) and [source manifest](data/processed/manifest.json).

## Coverage, including the lame-duck period

The **November 24, 2026 snapshot** contains 12,976,410 legislator vote records
before modeling filters, from 138 source CSVs. The House data ends on **November
19, 2026** and the Senate data on **November 20, 2026**. It includes **13 House and
23 Senate post-election roll calls** dated after November 3, before modeling
filters. The lame-duck period belongs to the 119th Congress; it is not a separate
Congress or a separate effect estimate in this analysis.

The 2025–2026 term is **in progress**. Open markers and dashed connections in the
main figure distinguish it from completed terms. Comparing a partial term with
completed terms requires care because the vote agenda and exposure differ. Chart
labels show the two main calendar years; a term can include closing votes in early
January of the following year.

## What makes the workflow reproducible

1. Source URLs, retrieval times, SHA-256 checksums, settings, and library versions
   are recorded. Downloads are cached and verified before reuse.
2. Keys, joins, vote codes, and coverage are checked before modeling. Presidential
   positions embedded in congressional files are explicitly excluded. Duplicate
   legislator/roll-call records and unknown member IDs cause errors.
3. The SVD sees votes only. Party labels enter the subsequent evaluation and
   plotting, not the embedding. Other parties remain in the SVD.
4. Scale- and rotation-invariant party separation is tracked instead of comparing
   raw SVD coordinates between independently fitted Congresses.
5. Observed agreement, NOMINATE comparisons, missingness, dimensionality, and five
   specifications provide checks on interpretation. Scientific unit tests run
   locally and are configured for GitHub Actions.

![Voting maps across selected terms](reports/figures/voting_maps.png)

The overview labels the **top member per party in three categories**:

- **E — outer extreme:** most outward position on the first SVD axis.
- **O — within-party outlier:** greatest two-dimensional distance from their own party's centroid.
- **C — closest to the opposite party:** smallest two-dimensional distance to the opposing party's centroid.

A member can occupy more than one category, shown with a combined label such as
`C/O`. The C category captures voting-pattern similarity, not demonstrated
negotiation or willingness to compromise. O is a relative distance ranking, not
an outlier significance test. All ranks are among retained members within a term.

Detail figures show the **top three per party** in each category:
[outer extremes](reports/figures/voting_extremes.png),
[own-party outliers](reports/figures/voting_outliers.png), and
[closest to the opposite party](reports/figures/voting_cross_party_proximity.png).
The [member-profile table](data/processed/voting_profiles.csv) records all three
rankings, distances, participation, and coverage for every fitted chamber-Congress.
The original [outward-ranking table](data/processed/voting_extremes.csv) is retained.

## PCA comparison

Ordinary covariance PCA reproduces the centered SVD maps and separation scores:
this is a mathematical equivalence, not independent evidence. A separate
covariance eigensolver verifies it across all 46 chamber–Congress datasets;
maximum aligned score relative error is below 7 × 10⁻¹⁵.

Standardized PCA divides each mean-imputed roll call by its sample standard
deviation. This gives each retained vote unit variance and can give nearly
unanimous votes more influence. The completed-term increase remains:

| Chamber | Method | 1981–1982 separation | 2023–2024 separation |
|---|---|---:|---:|
| House | Covariance PCA / centered SVD | 0.573 | 0.919 |
| House | Standardized PCA | 0.485 | 0.877 |
| Senate | Covariance PCA / centered SVD | 0.662 | 0.906 |
| Senate | Standardized PCA | 0.643 | 0.879 |

![PCA versus centered SVD](reports/figures/pca_svd_comparison.png)

Both variants include E/O/C labels in overview maps and top-three detail maps.
[PCA profiles](data/processed/pca_voting_profiles.csv) contain all ranks;
[PCA–SVD comparisons](data/processed/pca_svd_comparison.csv) record numerical
agreement and weighting sensitivity. The original November 24, 2026 data snapshot
is preserved; this PCA addition does not retrieve newer votes.

## Reproduce

Python 3.12 is the tested environment. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
congress-svd --as-of 2026-11-24
python -m pytest -q
jupyter lab notebooks/01_congress_polarization.ipynb
```

The first run downloads approximately 360 MB. Raw files and the virtual environment
are excluded from Git. Derived tables, figures, and the executed notebook are
included for inspection. To rebuild from an existing raw cache:

```bash
congress-svd --offline --as-of 2026-11-24
jupyter nbconvert --to notebook --execute --inplace notebooks/01_congress_polarization.ipynb
jupyter nbconvert --to html --template classic --output congress_polarization --output-dir reports notebooks/01_congress_polarization.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_pca_comparison.ipynb
jupyter nbconvert --to html --template classic --output pca_comparison --output-dir reports notebooks/02_pca_comparison.ipynb
```

The main command also builds both PCA variants. To rerun only the PCA extension
against the exact cached SVD snapshot, use `python -m congress_svd.pca`.
It verifies the original source checksums and cutoff before fitting.

For a smaller first run, use a separate directory to preserve full-study outputs:

```bash
congress-svd --start 119 --end 119 --chambers Senate --as-of 2026-11-24 --root demo
```

To include later votes, run `congress-svd --refresh --as-of YYYY-MM-DD`, replacing
the date, then reexecute the notebook. Refresh updates all selected raw files,
including historical corrections. The notebook reads its cutoff from the manifest.
Update the README's snapshot-specific findings when publishing a refreshed run.

`requirements-lock.txt` records the tested Python 3.12 macOS environment; another
platform may need its own dependency resolution. To use these recorded versions,
install the lock file before `python -m pip install --no-build-isolation -e .`.
An as-of filter does not reconstruct an earlier database release: byte-for-byte
reproduction requires retaining the raw files matching the recorded checksums.

## Repository map

```text
notebooks/01_congress_polarization.ipynb   Executed narrative and SVD walkthrough
notebooks/02_pca_comparison.ipynb          Executed PCA comparison and labeled maps
src/congress_svd/data.py                 Download, provenance, data validation
src/congress_svd/analysis.py             Matrix preparation, SVD, metrics
src/congress_svd/pipeline.py             CLI workflow and figures
src/congress_svd/pca.py                  Covariance eigensolver and PCA workflow
data/raw/                               Local raw cache; excluded from Git
data/processed/                         Metrics, coordinates, loadings, audits
reports/congress_polarization.html      Standalone browser-readable report
reports/figures/                        PNG and SVG exports
docs/methodology.md                     Definitions, limitations, references
tests/                                 Scientific invariants and edge cases
```

## Interpretation and next research questions

This measures legislative voting separation, not public polarization or personal
extremism. Mean imputation can shrink incomplete records toward the center, while
coverage filters exclude some absent or short-serving members. Party balance,
membership, and agenda change over time. Independently fitted axes are not a
shared ideological scale, and two-dimensional summaries omit some voting variation.
NOMINATE uses related voting data, so it supplies convergent evidence rather than
independent ground truth. No causal effects or uncertainty intervals are claimed.

Useful extensions are bill-cluster resampling with full refitting, matched-duration
comparisons for the unfinished term, stratification by vote type, and a separate
session-level analysis of lame-duck voting. The current project completes a
descriptive analysis; these are additional research questions.

## Attribution

The inspiration is [Lawrence Sirovich's 2003 Supreme Court study](https://doi.org/10.1073/pnas.1132164100)
and [Stephen A. Weis's Senate SVD essay](https://saweis.net/svd/). Sirovich was
affiliated with Mount Sinai; Weis applied a related approach to Senate votes.
This project extends the approach with broader coverage, documented preprocessing,
explicit metrics, and sensitivity checks. It is not an exact replication.

Data: Lewis, Jeffrey B., Keith Poole, Howard Rosenthal, Adam Boche, Aaron Rudkin,
and Luke Sonnet (2026). *Voteview: Congressional Roll-Call Votes Database*.
[Voteview downloads](https://voteview.com/data). Cite the original authors and
dataset when reusing the analysis. Upstream data rights remain with their providers.
