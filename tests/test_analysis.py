"""Scientific invariants and failure cases; no network required."""
import numpy as np
import pandas as pd
import pytest

from congress_svd.analysis import Specification, cross_party_agreement, decompose, party_separation, prepare_matrix
from congress_svd.data import read_tables
from congress_svd.analysis import rank_voting_extremes, rank_voting_profiles


def fixture_tables():
    choices = [[1, 1, 6, 6], [1, 1, 6, 6], [6, 6, 1, 1], [6, 6, 1, 1]]
    votes = pd.DataFrame([(i, j, c) for i, row in enumerate(choices)
                          for j, c in enumerate(row)], columns=["icpsr", "rollnumber", "cast_code"])
    members = pd.DataFrame({"icpsr": range(4), "party_code": [100, 100, 200, 200]})
    return votes, members


def test_perfect_party_split_is_recovered_without_labels():
    votes, members = fixture_tables()
    matrix, raw, roster, _ = prepare_matrix(votes, members)
    scores, energy, _ = decompose(matrix)
    assert party_separation(scores, roster.party_code) == pytest.approx(1)
    assert energy[0] == pytest.approx(1)
    assert cross_party_agreement(raw, roster.party_code) == pytest.approx(0)
    shuffled = members.assign(party_code=[200, 100, 200, 100])
    other, *_ = prepare_matrix(votes, shuffled)
    np.testing.assert_allclose(matrix, other)


def test_extreme_labels_follow_outward_scores_and_survive_sign_flip():
    data = pd.DataFrame({"chamber": "Senate", "congress": 119,
                         "icpsr": range(7), "party_code": [100, 100, 100, 200, 200, 200, 328],
                         "svd1": [-4., -2., -1., 1., 3., 5., -100.]})
    ranked = rank_voting_extremes(data, top_n=2)
    assert ranked.icpsr.tolist() == [0, 1, 5, 4]
    assert ranked.party_extreme_rank.tolist() == [1, 2, 1, 2]
    reflected = rank_voting_extremes(data.assign(svd1=-data.svd1), top_n=2)
    assert ranked.icpsr.tolist() == reflected.icpsr.tolist()


def test_profiles_distinguish_extremes_outliers_and_opposite_party_proximity():
    data = pd.DataFrame({"chamber": "Senate", "congress": 119, "icpsr": range(9),
                         "party_code": [100] * 4 + [200] * 4 + [328],
                         "svd1": [-4., -3., 0., -3., 3., 4., 6., 4., 100.],
                         "svd2": [0., 0., 0., 8., 0., 0., 0., 8., 100.]})
    ranked = rank_voting_profiles(data, top_n=1)
    expected = {(100, "outer_extreme"): 0, (100, "own_party_outlier"): 3,
                (100, "closest_opposite"): 2, (200, "outer_extreme"): 6,
                (200, "own_party_outlier"): 7, (200, "closest_opposite"): 4}
    actual = ranked.set_index(["party_code", "category"]).icpsr.to_dict()
    assert actual == expected


def test_distance_rankings_are_invariant_to_rotation_translation_and_scale():
    rng = np.random.default_rng(75)
    points = rng.normal(size=(20, 2))
    data = pd.DataFrame({"chamber": "House", "congress": 119, "icpsr": range(20),
                         "party_code": [100] * 10 + [200] * 10,
                         "svd1": points[:, 0], "svd2": points[:, 1]})
    q, _ = np.linalg.qr(rng.normal(size=(2, 2)))
    transformed = 7 * points @ q + 20
    changed = data.assign(svd1=transformed[:, 0], svd2=transformed[:, 1])
    a = rank_voting_profiles(data).query("category != 'outer_extreme'")
    b = rank_voting_profiles(changed).query("category != 'outer_extreme'")
    assert a.icpsr.tolist() == b.icpsr.tolist()
    np.testing.assert_allclose(a.distance_to_opposite_party, b.distance_to_opposite_party)


def test_separation_is_rotation_scale_and_translation_invariant():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(20, 2))
    parties = [100] * 10 + [200] * 10
    q, _ = np.linalg.qr(rng.normal(size=(2, 2)))
    assert party_separation(z, parties) == pytest.approx(party_separation(7 * z @ q + 19, parties))


def test_svd_geometry_survives_vote_polarity_reversal():
    rng = np.random.default_rng(4)
    matrix = rng.normal(size=(8, 12))
    z, e, _ = decompose(matrix)
    flipped = matrix.copy()
    flipped[:, [1, 3, 5]] *= -1
    z2, e2, _ = decompose(flipped)
    np.testing.assert_allclose(z @ z.T, z2 @ z2.T, atol=1e-10)
    np.testing.assert_allclose(e, e2)


def test_absence_is_not_nay_and_zero_is_not_eligible():
    votes, members = fixture_tables()
    votes.loc[(votes.icpsr == 0) & (votes.rollnumber == 0), "cast_code"] = 9
    votes.loc[(votes.icpsr == 2) & (votes.rollnumber == 0), "cast_code"] = 0
    matrix, raw, roster, _ = prepare_matrix(votes, members, Specification(min_participation=.7))
    assert np.isnan(raw.loc[0, 0])
    assert np.isnan(raw.loc[2, 0])
    assert roster.loc[0, "participation"] == .75
    assert roster.loc[2, "participation"] == 1
    # Mean imputation followed by centering puts missing entries at zero residual.
    assert matrix[0, 0] == pytest.approx(0)


def test_duplicate_votes_fail_loudly():
    votes, members = fixture_tables()
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_matrix(pd.concat([votes, votes.iloc[[0]]]), members)


def test_unanimous_data_cannot_support_polarization_analysis():
    votes, members = fixture_tables()
    with pytest.raises(ValueError, match="Too few non-unanimous"):
        prepare_matrix(votes.assign(cast_code=1), members)


def test_agreement_ignores_missing_instead_of_counting_it_as_disagreement():
    raw = pd.DataFrame([[1, 1], [1, np.nan], [1, -1], [1, -1]])
    # Second vote has only one observed Democrat; only first is eligible.
    assert cross_party_agreement(raw, [100, 100, 200, 200]) == pytest.approx(1)


def test_announced_votes_are_only_included_when_requested():
    votes, members = fixture_tables()
    votes.loc[0, "cast_code"] = 2
    spec = Specification(min_participation=.7)
    _, raw, _, _ = prepare_matrix(votes, members, spec)
    assert np.isnan(raw.loc[0, 0])
    _, raw, _, _ = prepare_matrix(votes, members, Specification(include_announced=True))
    assert raw.loc[0, 0] == 1


def test_presidential_positions_are_excluded_but_unknown_members_raise(tmp_path):
    votes, members = fixture_tables()
    votes = votes.assign(congress=97, chamber="House")
    president = pd.DataFrame({"icpsr": [99907], "rollnumber": [0], "cast_code": [1],
                              "congress": [97], "chamber": ["House"]})
    votes = pd.concat([votes, president, president], ignore_index=True)
    members = members.assign(congress=97, chamber="House", bioname="Member", nominate_dim1=0.0)
    members = pd.concat([members, pd.DataFrame({"icpsr": [99907], "congress": [97],
                        "chamber": ["President"], "bioname": ["President"], "party_code": [200], "nominate_dim1": [0.5]})])
    rolls = pd.DataFrame({"rollnumber": range(4), "congress": 97, "chamber": "House", "date": "1981-02-01"})
    for name, table in [("votes", votes), ("members", members), ("rollcalls", rolls)]:
        table.to_csv(tmp_path / f"H097_{name}.csv", index=False)
    tables = read_tables(97, "House", tmp_path)
    assert tables["presidential_records_excluded"] == 2
    assert 99907 not in tables["votes"].icpsr.values
    votes = votes.drop_duplicates()
    votes.loc[votes.icpsr == 99907, "icpsr"] = 88888
    votes.to_csv(tmp_path / "H097_votes.csv", index=False)
    with pytest.raises(ValueError, match="unknown members"):
        read_tables(97, "House", tmp_path)
