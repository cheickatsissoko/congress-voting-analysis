# Extending parliamentary prediction to OECD countries

Checked December 2, 2026. The practical split is between obtaining member-level
votes for a map and joining motion context for domain-specific prediction. Country
models should initially be trained separately. Yes/No directions, abstentions,
party systems and parliamentary procedures are not interchangeable across countries.

## Sweden: actual bulk-file audit completed

Downloaded the official 2024/25 [Riksdag voting archive](https://data.riksdagen.se/dataset/katalog/dataset-votering.html).
It contains 228,944 records, 371 distinct member IDs (including replacements), and
656 roll calls from September 25, 2024 to June 18, 2025. There are no duplicate
member/vote keys and no roll call with multiple dates. Party labels include eight
named parties and a dash label. The CSV has **no header**, 14 columns, and member
IDs with leading zeros that must remain strings.

Vote codes are Ja (Yea), Nej (Nay), Avstår (abstain), and Frånvarande (absent).
Abstention and absence should remain distinct; a binary pilot can score Ja/Nej only
while explicitly reporting excluded choices. The audit and SHA-256 are saved in
`data/processed/oecd_sweden_feasibility.json`; the raw ZIP stays in the ignored cache.
`python -m congress_svd.oecd_probe .cache/oecd-sweden-202425.zip` repeats the audit.

**Assessment:** historical SVD/PCA and hidden-vote reconstruction are a relatively
small adapter task. General policy prediction is moderate work: the bulk file has
report identifiers and proposal points, but no motion descriptions. Join these to
[official documents](https://www.riksdagen.se/sv/dokument-och-lagar/riksdagens-oppna-data/anvandarstod/sa-fungerar-dokument-id/)
and review Swedish policy labels. The document-API join has not yet been tested;
no Swedish predictive model is claimed as completed.

## Other practical candidates

| Country | Voting source | Prediction work remaining |
|---|---|---|
| UK | [Commons Votes API](https://commonsvotes-api.parliament.uk/swagger/ui/index), modern Commons records from 2016 | Assemble member choices and motion text, handle tellers, date-aware party membership and bill grouping. English context makes a first text model easier. |
| France | [Assemblée nationale individual public votes](https://data.assemblee-nationale.fr/travaux-parlementaires/votes), downloadable JSON/XML | Join actors/groups and motion/amendment context; review French issue labels and changing coalitions. Moderate integration. |
| Germany | [BTVote](https://doi.org/10.7910/DVN/24U1FR), historical individual votes 1949–2021 | Join member and motion datasets; add a separate recent-data adapter. Attractive for long historical coverage; domain-text access requires inspection. |
| Chile | [Prepared voting matrices](https://pmc.ncbi.nlm.nih.gov/articles/PMC12595135/), 2002–June 2025 in the documented release | Matrices simplify the map; inspect availability of dated bill text and vote-level metadata for prospective splits. The 2022–2026 term label does not imply complete 2026 coverage. |

These are engineering estimates, not completed imports or guarantees of comparable
coverage. Only the Swedish bulk file has been downloaded and audited in this update.

## Recommended common interface

Use three tables: member choices (`country`, `chamber`, `session`, `member_id`,
`rollcall_id`, `choice`); membership history (`member_id`, `party`, validity dates);
and motions (`rollcall_id`, vote date, bill-family ID, question, description, text
publication date, reviewed domain and direction). Fit each country's historical
embedding and predictive models separately. Reuse the date/bill splitting and
metrics code, not US-specific party codes or keyword labels.

Start with Sweden for the vote adapter, then UK for the English-language context
model. Treat cross-country comparison as a later methodological task. A common
PCA axis or common Yea probability is not automatically a common policy stance.
