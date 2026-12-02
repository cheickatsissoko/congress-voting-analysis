# Following current senators across policy issues

## Scope and freshness

The tracker selects **currently serving senators**, not the incoming January 2027
cohort. The official Senate XML roster was retrieved December 2, 2026. A fresh
Voteview request still returned Senate roll calls only through November 20, 2026.
The two dates are displayed separately. Kevin Hern appears on the current roster
but has no matched Senate record in these Voteview files. His predecessor's votes
are not assigned to him. The 23 covered post-November-3 roll calls are not the
complete lame-duck session.

Historical Senate evidence spans Congresses 111–119 (2009 onward). This is a view
of today's senators through their covered histories; it is not the full historical
Senate and should not be used as an unbiased historical polarization sample.
Member-level links use Bioguide IDs, not names or seat/state succession.

## Fourteen issues

1. Cannabis legalization and regulation: distinguish legalization, medical research,
   banking and hemp.
2. Marriage equality: civil marriage recognition, including same-sex marriage.
3. Healthcare access and affordability: coverage, Medicare/Medicaid and drug costs;
   this does not automatically measure universal-healthcare support.
4. Police and criminal-justice reform: policing, accountability, sentencing and prisons.
5. Gun laws and firearm safety.
6. Abortion and reproductive rights.
7. Immigration, asylum and border policy.
8. Climate, energy and environment.
9. Voting rights and election rules.
10. Taxes and economic distribution.
11. Labor rights and wages.
12. Education and student debt.
13. Military action and war powers.
14. Social Security and retirement.

These are a starting research taxonomy, not a claim about which issues voters rank
highest. Definitions and transparent matching patterns are versioned in
`data/annotations/issue_taxonomy.json`.

## Context determines eligibility

Descriptions and the actual vote question are screened together. Presidential
nominations are excluded from policy comparisons even when the agency name matches
an issue. Cloture, motions to proceed/table, points of order and appeals are shown
separately as procedural evidence. Reserve-fund and sense-of-Senate amendments are
nonbinding signals. Generic motions with insufficient context require review.
Passage, joint resolutions, conference reports and ordinary amendments are
**substantive candidates**, not automatically validated policy positions.

A Yea on repeal, an expansion, or tabling the same proposal can imply different
policy directions. Consequently the report never summarizes a person's raw Yea
percentage as "support for healthcare" or another broad issue. The current issue
readiness table cross-references the original train/validation/test windows. Under
this stricter substantive screen, every issue lacks adequate standalone predictive
coverage in at least one window. No new 14-issue prediction model has been trained.

Five selected historical motions have a manually checked interpretation and an
explicit official source link: ACA passage, First Step Act concurrence, Bipartisan
Safer Communities Act concurrence, Respect for Marriage Act passage and Inflation
Reduction Act passage. The IRA remains a combined package, not separate votes on
climate, tax and healthcare. Reviewed labels apply to that precise motion, never
all amendments on the same bill. Other matches remain provisional. These examples
are illustrative, not a representative political scorecard.

The value of context is concrete: S.756 originally concerned marine debris but
carried the First Step Act in the reviewed 2018 motion. S.2938 originally named a
courthouse but carried the 2022 gun-safety package. Title-only screening misses these
changes. The reviewed annotation file preserves the exact Congress, roll number,
question context and source for each correction.

## What to follow

Select a senator, issue and time window in `reports/senator_issue_tracker.html`.
The report provides motion-level Yea/Nay/nonvoting evidence, current and historical
coverage, reviewed examples, official links, and the count of distinct bill groups.
It also supports a browser-local follow list. That list does not send data anywhere,
schedule alerts, or refresh the report automatically.

Party-departure statistics use the senator's party **at the time of the vote**.
For an actual Yea/Nay, compare with at least five other observed same-party voters,
excluding the member themself. Ties are undefined. Peer baselines are computed from
the complete historical Senate before filtering to current members. Displayed rates
require ten comparable choices. Always inspect the numerator, denominator and bill
count: repeated procedural steps are not independent policy decisions. Departure is
not proof of compromise or moderation.

Not voting, present, paired/announced votes, code 0 nonmembership and missing records
remain separate. A missing record can mean no service at that date or delayed source
coverage. Neither is a Nay. No keyword matches does not prove no relevant action:
committee votes, unanimous consent and missing terminology can escape this dataset.
For example, [medical cannabis research legislation](https://www.congress.gov/bill/117th-congress/house-bill/8454)
is different from a recorded individual vote on cannabis legalization.

## Original prediction sample sizes

There was **one chronological training set**, not 215 separate training sets:

| Stage | Roll calls | Observed senator choices | Members |
|---|---:|---:|---:|
| Earlier historical PCA | 234 retained | Separate input matrix | 100 |
| Training | 215 | 21,064 | 100 |
| Validation | 80 | 7,754 | 100 |
| Test | 48 | 4,560 | 99 |

Twenty later roll calls were purged for repeated bill IDs across time windows.
The four hidden-member illustrations had separate 75/25 member splits and are not
additional independent future-bill training evaluations. Many choices come from
the same bill, so the member-choice count is not an independent sample count.

## Reproduce and extend

The original modeling snapshot stays unchanged. Tracker sources use their own cache:

```bash
python -m congress_svd.issue_tracker --as-of 2026-12-02 --refresh
python -m congress_svd.issue_tracker --as-of 2026-12-02
```

The first command makes new public-source requests. A later retrieval is not an
archival reconstruction of the roster on that date; the `as_of` label should be the
actual retrieval date when refreshing. For later updates, supply the actual new
date. Preserve cached files and their checksums for exact reproduction. Historical
111–118 raw data come from the original manifest. The code also expects the original
prediction split files for its readiness audit.

The shipped derived tables and report can be inspected without downloading raw
sources. `motion_context_audit.csv` contains every screened motion, including
excluded nominations/procedures; `member_choices.csv.gz` links member choices to
those motion IDs. `senator_issue_summary.csv` retains all 100 × 14 × 3 combinations,
including zero evidence. `reviewed_senator_votes.csv` contains 500 explicit
member/example combinations. The manifest stores sources, hashes and limitations.

Next steps for stronger insight are additional motion-level review, bill-subject
and amendment-text joins, more historical issue observations, and sponsor or
committee evidence presented separately from floor votes. Any future predictive
model must rebuild its historical features within each time split and keep issue
labels/direction separate from motion outcomes.

Sources: [official current roster](https://www.senate.gov/senators/),
[Voteview vote-field definitions](https://www.voteview.com/articles/data_help_rollcalls),
and the official roll-call links in each reviewed annotation.
