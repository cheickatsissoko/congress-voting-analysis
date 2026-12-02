"""Party-blind matrix preparation and SVD, followed by descriptive evaluation."""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.linalg import svd
from scipy.stats import spearmanr


@dataclass(frozen=True)
class Specification:
    name: str = "baseline"
    min_participation: float = 0.8
    min_term_coverage: float = 0.5
    min_rollcall_coverage: float = 0.5
    min_minority_share: float = 0.0
    include_announced: bool = False
    centered: bool = True
    imputation: str = "rollcall_mean"


SPECS = [Specification(),
         Specification(name="high_coverage", min_participation=0.9, min_term_coverage=0.75),
         Specification(name="contested_votes", min_minority_share=0.05),
         Specification(name="include_paired_announced", include_announced=True),
         Specification(name="zero_uncentered", centered=False, imputation="zero")]


def prepare_matrix(votes, members, spec=Specification()):
    """Return centered/imputed matrix, raw observed choices, roster, and audit."""
    if votes.duplicated(["icpsr", "rollnumber"]).any():
        raise ValueError("Duplicate member/roll-call records")
    if not votes.cast_code.isin(range(10)).all():
        raise ValueError("Unexpected cast_code")
    codes = votes.pivot(index="icpsr", columns="rollnumber", values="cast_code").sort_index()
    mapping = {1: 1.0, 6: -1.0}
    if spec.include_announced:
        mapping.update({2: 1.0, 3: 1.0, 4: -1.0, 5: -1.0})
    values = codes.apply(lambda col: col.map(mapping))
    eligible = codes.notna() & codes.ne(0)
    observed = values.notna()
    participation = observed.sum(axis=1) / eligible.sum(axis=1).replace(0, np.nan)
    coverage = observed.mean(axis=1)
    keep_members = (participation >= spec.min_participation) & (coverage >= spec.min_term_coverage)
    values = values.loc[keep_members]
    if len(values) < 4:
        raise ValueError("Too few members after coverage filters")
    # No party information is used to retain votes or construct the matrix.
    p_yea = values.eq(1).sum() / values.notna().sum().replace(0, np.nan)
    minority = np.minimum(p_yea, 1 - p_yea)
    keep_votes = ((values.notna().mean() >= spec.min_rollcall_coverage)
                  & (minority > 0) & (minority >= spec.min_minority_share))
    raw = values.loc[:, keep_votes]
    if raw.shape[1] < 2:
        raise ValueError("Too few non-unanimous roll calls after filtering")
    means = raw.mean()
    if spec.imputation == "rollcall_mean":
        filled = raw.fillna(means)
    elif spec.imputation == "zero":
        filled = raw.fillna(0.0)
    else:
        raise ValueError("Unknown imputation strategy")
    if spec.centered:
        filled = filled - filled.mean()
    roster = members.set_index("icpsr").loc[raw.index].copy()
    roster["participation"] = participation.loc[raw.index]
    roster["term_coverage"] = coverage.loc[raw.index]
    audit = {"members_before": len(codes), "members_retained": len(raw),
             "rollcalls_before": codes.shape[1], "rollcalls_retained": raw.shape[1],
             "missing_fraction_retained": float(raw.isna().to_numpy().mean()),
             "specification": asdict(spec)}
    return filled.to_numpy(dtype=float), raw, roster, audit


def decompose(matrix):
    """Use UΣ member scores; squared singular values measure matrix energy."""
    u, singular, vt = svd(matrix, full_matrices=False, check_finite=True)
    energy = np.square(singular)
    if energy.sum() <= 1e-12:
        raise ValueError("Matrix has no voting variation")
    # Deterministic, party-blind display orientation: largest loading is positive.
    for j in range(min(2, len(singular))):
        sign = 1 if vt[j, np.argmax(abs(vt[j]))] >= 0 else -1
        u[:, j] *= sign
        vt[j, :] *= sign
    return u[:, :2] * singular[:2], energy / energy.sum(), vt[:2]


def party_separation(scores, parties):
    """Between-party / total sum of squares in the two-component D/R space.

    Invariant to rotation, reflection, translation, and common rescaling.
    Not a universal measure of ideology or a causal estimand.
    """
    parties = np.asarray(parties)
    selected = np.isin(parties, [100, 200])
    z, p = np.asarray(scores)[selected], parties[selected]
    if any((p == code).sum() < 2 for code in (100, 200)):
        return float("nan")
    center = z.mean(axis=0)
    total = np.square(z - center).sum()
    between = sum((p == code).sum() * np.square(z[p == code].mean(axis=0) - center).sum()
                  for code in (100, 200))
    return float(between / total) if total > 1e-12 else float("nan")


def rank_voting_extremes(coordinates, top_n=3):
    """Rank outward positions along SVD 1, separately by party and fitted term.

    Orient the axis so the Republican mean is larger. Select the lowest
    Democratic and highest Republican scores; this is not a general judgment
    about a legislator's ideology. Other parties are not assigned to D or R.
    """
    ranked = []
    for (_, _), group in coordinates.groupby(["chamber", "congress"], sort=True):
        d = group.loc[group.party_code == 100, "svd1"]
        r = group.loc[group.party_code == 200, "svd1"]
        if d.empty or r.empty or np.isclose(d.mean(), r.mean(), atol=1e-12, rtol=0):
            continue
        sign = 1 if r.mean() > d.mean() else -1
        group = group.copy()
        group["oriented_svd1"] = sign * group.svd1
        for party in (100, 200):
            selected = group[group.party_code == party].sort_values(
                ["oriented_svd1", "icpsr"], ascending=[party == 100, True]
            ).head(top_n).copy()
            selected["party_extreme_rank"] = np.arange(1, len(selected) + 1)
            selected["party"] = "Democratic" if party == 100 else "Republican"
            ranked.append(selected)
    return pd.concat(ranked, ignore_index=True) if ranked else pd.DataFrame()


def rank_voting_profiles(coordinates, top_n=3):
    """Rank extremes, own-party outliers, and proximity to the opposing party.

    Distances use both SVD dimensions, normalized by the chamber's RMS radius.
    Closeness means voting-pattern similarity, not demonstrated compromise.
    Outliers are a distance ranking, not a statistical significance claim.
    """
    ranked = []
    for _, group in coordinates.groupby(["chamber", "congress"], sort=True):
        group = group.copy()
        scores = group[["svd1", "svd2"]].to_numpy(copy=True)
        scores -= scores.mean(axis=0)
        radius = np.sqrt(np.square(scores).sum(axis=1).mean())
        parties = group.party_code.to_numpy()
        if radius <= 1e-12 or any(not (parties == p).any() for p in (100, 200)):
            continue
        scores /= radius
        centers = {p: scores[parties == p].mean(axis=0) for p in (100, 200)}
        delta = centers[200][0] - centers[100][0]
        group["oriented_svd1"] = (1 if delta >= 0 else -1) * group.svd1
        for party, opposing in ((100, 200), (200, 100)):
            subset = group.loc[parties == party].copy()
            subset["party"] = "Democratic" if party == 100 else "Republican"
            subset["distance_to_own_party"] = np.linalg.norm(scores[parties == party] - centers[party], axis=1)
            subset["distance_to_opposite_party"] = np.linalg.norm(scores[parties == party] - centers[opposing], axis=1)
            definitions = [("own_party_outlier", "distance_to_own_party", False),
                           ("closest_opposite", "distance_to_opposite_party", True)]
            if not np.isclose(delta, 0, atol=1e-12, rtol=0):
                definitions.append(("outer_extreme", "oriented_svd1", party == 100))
            for category, column, ascending in definitions:
                selected = subset.sort_values([column, "icpsr"], ascending=[ascending, True]).head(top_n).copy()
                selected["category"] = category
                selected["category_rank"] = np.arange(1, len(selected) + 1)
                ranked.append(selected)
    return pd.concat(ranked, ignore_index=True) if ranked else pd.DataFrame()


def cross_party_agreement(raw, parties):
    """Average observed D/R pair agreement per roll call, then across roll calls.

    Requires at least two observed voters in each party on that roll call.
    Imputed choices never enter this statistic.
    """
    d = raw.loc[np.asarray(parties) == 100]
    r = raw.loc[np.asarray(parties) == 200]
    dn, rn = d.notna().sum(), r.notna().sum()
    good = (dn >= 2) & (rn >= 2)
    pd_yea = d.eq(1).sum() / dn.replace(0, np.nan)
    pr_yea = r.eq(1).sum() / rn.replace(0, np.nan)
    agreement = pd_yea * pr_yea + (1 - pd_yea) * (1 - pr_yea)
    return float(agreement[good].mean())


def evaluate(votes, members, spec=Specification()):
    matrix, raw, roster, audit = prepare_matrix(votes, members, spec)
    scores, energy, loadings = decompose(matrix)
    roster["svd1"], roster["svd2"] = scores[:, 0], scores[:, 1]
    valid = roster.nominate_dim1.notna()
    rho = spearmanr(roster.loc[valid, "svd1"], roster.loc[valid, "nominate_dim1"]).statistic
    dem = roster.loc[roster.party_code == 100, "nominate_dim1"]
    rep = roster.loc[roster.party_code == 200, "nominate_dim1"]
    metrics = {k: v for k, v in audit.items() if k != "specification"}
    metrics.update({"spec": spec.name, "party_separation": party_separation(scores, roster.party_code),
                    "cross_party_agreement": cross_party_agreement(raw, roster.party_code),
                    "component1_energy": float(energy[0]), "top2_energy": float(energy[:2].sum()),
                    "nominate_gap_retained": float(rep.mean() - dem.mean()),
                    "abs_spearman_svd1_nominate": float(abs(rho)),
                    "democrats_retained": int((roster.party_code == 100).sum()),
                    "republicans_retained": int((roster.party_code == 200).sum())})
    return metrics, roster, energy, pd.DataFrame(loadings.T, index=raw.columns, columns=["loading1", "loading2"])
