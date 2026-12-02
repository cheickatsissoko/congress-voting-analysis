# Senate vote prediction and policy boundaries

This is an exploratory pilot for the 119th Senate, using the original November 24,
2026 Voteview snapshot. It is not a production forecast and does not use newer votes.
Run `python -m congress_svd.prediction` from the repository root.

## One member map, many conditional boundaries

The senator coordinates are fitted from votes on or before May 6, 2025. They remain
fixed across policy panels. This is ordinary PCA (equivalently centered SVD), with
the original baseline coverage filters and mean imputation. All 100 retained
senators' past histories are known at that date. This evaluates later choices for
that known cohort, not inductive generalization to never-observed legislators.
No target choices enter the historical PCA, imputation, or spectral clustering.

A model predicts `Yea/Nay = f(PC1, PC2, bill context)`. Context consists of training-only
TF–IDF of the vote description, question and detail, reduced to 12 text components,
plus four provisional topic flags. Interactions between coordinates and context
allow the same senator to vote differently on different bills. A policy panel fixes
a real bill's context and evaluates the model across the member-coordinate plane.
This extracts a conditional surface from the general model; it is not a separate
fit to the test bill. Regions far from actual senators are unsupported extrapolation.

There is no universal "healthcare boundary." A vote to expand a program, repeal it,
table an amendment, or end debate can reverse what Yea means. Broad healthcare tags
are not universal-healthcare labels; law-enforcement tags are not necessarily police
reform. A defensible pro/anti-policy boundary needs reviewed issue-specific direction
labels and amendment/procedural context. Do not average unlike Yea/Nay labels and
call the result support for a policy. Multiple specific bills within an issue can
be shown on the same fixed map.

## Future-roll-call experiment

Nominations are excluded from target votes. History uses the earliest quarter of
roll-call dates. Later legislative votes are split chronologically into training,
validation and test windows at approximately 60% and 80% of their roll-call rows.
Same-date observations stay together. Bill IDs seen in history or an earlier window
are purged from a later window; unnumbered motions use a hash of their description
and question. This leaves 215 training, 80 validation and 48 test roll calls.
Related bills with different IDs can still cross windows. No future membership
coverage is required. Only actual Yea/Nay choices are scored; absence is not Nay.

Text vocabulary, text reduction, feature scaling and supervised models are fitted
on training targets only. Candidate models have fixed, documented parameters:
logistic regression, linear SVM and approximate RBF-kernel SVM (128 Nyström features
and a linear SVM). The best embedding model is selected by validation balanced
accuracy. No hyperparameters or illustrated test bills are selected by test accuracy.
The first test bill in each tagged domain is displayed, regardless of performance.
The approximation makes a pooled model with thousands of member-vote observations
tractable. Exact RBF SVM is used in the smaller reconstruction experiment below.

Baselines include overall majority, historical party majority, historical kernel
cluster majority, and **party plus identical bill-context features**, with logistic
and approximate-RBF models. Party features replace the two PC coordinates with two
D/R indicators; independents have both indicators zero. This checks whether detailed
voting positions help beyond political affiliation under the same model family.
Simple historical party-majority prediction cannot know each new bill's direction;
it is intentionally distinguished from the stronger party-context baselines.

Report accuracy, pooled balanced accuracy and mean per-roll-call balanced accuracy,
with counts. Balanced accuracy averages Yea and Nay recall. Single-class roll calls
have undefined per-roll-call balanced accuracy and are omitted from that average.
Member choices within a roll call and votes within a bill are dependent: 4,560 test
choices do not mean 4,560 independent experiments. No uncertainty intervals or
statistical superiority claims are made. This is a single exploratory temporal split.

The predictor allowlist excludes vote results, Yea/Nay totals, NOMINATE estimates
and future votes. Voteview descriptions are from a retrospective snapshot, not a
verified archive of what was published before each vote. Therefore the temporal
test is retrospective simulation, not a certified real-time forecast. Congress.gov
summaries would need publication/version filtering before becoming predictors.

## Hidden-member reconstruction and clustering

For each of the four keyword domains, select the earliest later roll call with at
least 30 known-cohort observed voters and five members of each vote class. Reveal
75% of that vote's member labels and hold out 25%, stratified, with seed 42. Fit
logistic, linear-SVM and exact RBF-SVM models on the shared historical map.

RBF-affinity spectral clustering (three clusters, gamma=1, deterministic cluster-QR
assignment) is fitted only to historical coordinates, without party or target labels.
To predict a target choice, map each cluster to the majority of its revealed training
votes, falling back to the overall revealed majority. Clustering alone does not
label Yea or Nay. This uses the known cohort's historical covariates and is not a
new-member classifier. Compare with the revealed party-majority baseline.

Four high-accuracy examples do not establish forecasting power: they are small,
illustrative splits, and party majority performs equally well here. The future-bill
experiment is separate and harder. Detailed motion descriptions are saved in
`hidden_vote_examples.csv`; some keyword matches are broad and require review.

## Policy labels and extension

The regex vocabulary in `prediction.py` is a transparent, provisional, multi-label
screen. Every roll call and its split is exported for review. For the current
future test there are two healthcare-tagged and six military-action-tagged votes;
there are no gun or policing matches. Empty panels are intentional. Coverage is not
a claim that the Senate never considered those issues: short descriptions miss
relevant votes and can include irrelevant ones.

For stronger annotations, join bill IDs to [Congress.gov policy areas and subjects](https://github.com/LibraryOfCongress/api.congress.gov/blob/main/Documentation/BillEndpoint.md),
then inspect amendment text and the procedural question. Official API access requires
an API key; no key is required for this cached-data pilot. Add reviewed labels for
policy direction, preserve version/publication dates, and extend the temporal study
across more Congresses. Independently fitted congressional coordinates cannot be
pooled as though they were a single ideological ruler without an alignment design.

See [scikit-learn SVM documentation](https://scikit-learn.org/stable/modules/svm.html),
[spectral clustering](https://scikit-learn.org/stable/modules/clustering.html#spectral-clustering),
and [leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
