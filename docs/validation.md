# Validation record

Validated locally on November 25, 2026, using the November 24 source snapshot.

- Full offline pipeline completed across 46 chamber-Congress datasets and five
  specifications, producing 230 metric rows with no missing metric values.
- Recomputed metrics match the previous saved results within relative tolerance
  1e-10 and absolute tolerance 1e-12. Presidential-row exclusion counts were added
  to the output audit.
- All 12 scientific tests pass. Tests cover party-blind fitting, known synthetic
  separation, invariance to rotation and vote polarity, missing-vote semantics,
  invalid/duplicate data, presidential positions, label-ranking invariance, and two-dimensional proximity/outlier ranking invariance.
- All 13 notebook code cells executed successfully with no error outputs.
- Seven PNG figures were visually inspected across the finalization and annotation
  updates. The overview labels one member per party/category; three detail maps
  label the top three per party for outer extremes, within-party outliers, and
  proximity to the opposing party. SVG versions are included.
- The profile table contains 828 category-member records: three per major party,
  per category, in each of 46 chamber-Congress groups. The 276 outward-extreme
  records match the original table exactly. Multiple categories can select the
  same individual. All ranks are restricted to retained members.
- Python dependency checks report no broken requirements. GitHub Actions is
  configured for the offline tests; it has not been run remotely.

See the notebook for results, `methodology.md` for definitions, and
`data/processed/manifest.json` at the repository root for source checksums and
scientific package versions. The ongoing Congress is explicitly distinguished
from completed terms. No causal effects or confidence intervals are claimed.

## PCA extension — November 28, 2026

The original November 24 data snapshot was reused without refreshing votes.

- Both covariance and standardized PCA completed for all 46 datasets: 92 fits.
- Covariance PCA used an independent member-covariance eigensolver. Maximum
  relative score error after orthogonal alignment was 6.94e-15; maximum absolute
  separation difference was 2.22e-15 and top-two variance difference 9.99e-16.
- All 828 covariance-PCA member/category/rank selections match the SVD table.
- Standardized PCA changes weighting but retains the completed-term endpoint
  increase in both chambers. Its largest absolute separation difference from
  baseline across all terms is 0.105.
- All 20 tests pass, including covariance/SVD equivalence for tall and wide
  matrices, correlation-matrix eigenvalues, scaling invariance, rank-one and
  constant-column behavior, invalid inputs, and PCA map output naming.
- The PCA notebook executes successfully and embeds nine figures. Both PCA
  variants export overview, extremes, outliers, and cross-party-proximity maps
  in PNG and SVG, plus the SVD/PCA trend comparison.
- The source manifest hash, reference table hashes, software versions, and cutoff
  are recorded in `data/processed/pca_manifest.json`.

- The integrated CLI completed an offline Senate-119 smoke run in a separate
  cache directory, including all five SVD specifications and both PCA variants.

## Senate prediction and OECD feasibility — December 2, 2026

- Historical Senate PCA uses only votes through May 6, 2025; 100 senators retained.
- Later legislative targets have 215 training, 80 validation and 48 test roll calls,
  with 20 repeated-bill observations purged. No bill-group overlaps across splits.
- Validation selected the approximate RBF SVM among PCA/context models. Test pooled
  balanced accuracy is 0.7673 versus 0.7510 for the party/context RBF baseline.
  This is a single exploratory split, with no uncertainty or superiority claim.
- Four separate hidden-member illustrations show no improvement over the revealed
  party-majority baseline. They are not future-bill forecasts.
- All 24 scientific tests pass, including allowed predictor fields, temporal bill
  purging, multi-label policy screens and member-by-context interactions.
- The third notebook executed successfully. Prediction figures were inspected and
  exported in PNG/SVG; source-snapshot checksums were verified before fitting.
- The official Swedish 2024/25 bulk archive was actually downloaded and audited:
  228,944 records, 371 distinct member IDs and 656 roll calls; no duplicate keys.
  No Swedish predictive model or motion-text join has been completed.

## Current-senator issue tracker — December 2, 2026

- Refetched current Senate Voteview files and the official Senate XML roster into
  a separate cache. Voteview still ends November 20; roster freshness is displayed
  independently. All 100 current senators remain visible, including the unmatched
  Kevin Hern record. Historical joins use Bioguide IDs.
- Screened 989 issue-matching motions across Congresses 111–119, retaining types
  and exclusions in the audit. Fourteen issues and three periods yield 4,200
  senator/issue summaries, including zero evidence. Five reviewed examples produce
  500 explicit senator/example records with official links.
- The original modeling sample sizes were recomputed from observed choices and
  the frozen split files: 21,064 train, 7,754 validation and 4,560 test choices.
- All 29 tests pass. Added checks cover nomination exclusion, procedural versus
  substantive context, nonbinding signals, peer-majority ties/self-exclusion,
  nonvoting semantics and motion-level annotation boundaries.
- All six code cells in the current-senator notebook executed successfully with
  no error outputs.
- An isolated headless Chrome session exercised report filters, reviewed marriage
  evidence, an unmatched current senator, empty cannabis coverage and local follow
  controls. Desktop/mobile renders were inspected. No live browser profile was used.
- No standalone 14-issue forecasting model was trained; the readiness audit shows
  insufficient coverage under the stricter screen.
