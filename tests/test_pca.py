"""PCA geometry, weighting, and independent covariance reference checks."""
import numpy as np
import pytest
from congress_svd.analysis import decompose, party_separation
from congress_svd.pca import principal_components


@pytest.mark.parametrize("shape", [(12, 30), (30, 12)])
def test_covariance_pca_reproduces_centered_svd(shape):
    x = np.random.default_rng(71).normal(size=shape) + np.arange(shape[1])
    scores, fractions, loadings, variance, _ = principal_components(x)
    svd_scores, svd_fractions, svd_loadings = decompose(x - x.mean(axis=0))
    np.testing.assert_allclose(scores, svd_scores, atol=1e-10)
    np.testing.assert_allclose(fractions, svd_fractions, atol=1e-12)
    np.testing.assert_allclose(loadings, svd_loadings, atol=1e-10)
    np.testing.assert_allclose(variance[:2], scores.var(axis=0, ddof=1), atol=1e-12)
    np.testing.assert_allclose(scores, (x - x.mean(axis=0)) @ loadings.T, atol=1e-10)


def test_standardized_pca_matches_correlation_eigenvalues_and_scale_invariance():
    x = np.random.default_rng(2).normal(size=(20, 5)) * [1, 3, 8, 2, 4]
    scores, fractions, _, variance, _ = principal_components(x, True)
    expected = np.linalg.eigvalsh(np.corrcoef(x, rowvar=False))[::-1]
    np.testing.assert_allclose(variance, expected, atol=1e-12)
    transformed, fractions2, *_ = principal_components(x * [2, 7, 1, 9, 3] + 50, True)
    np.testing.assert_allclose(scores @ scores.T, transformed @ transformed.T, atol=1e-10)
    np.testing.assert_allclose(fractions, fractions2, atol=1e-12)
    covariance_scores, *_ = principal_components(x)
    assert not np.allclose(scores @ scores.T, covariance_scores @ covariance_scores.T)


def test_rank_one_and_constant_columns_are_finite():
    x = np.array([[-1., 3., 1.], [-1., 3., 1.], [1., 3., -1.], [1., 3., -1.]])
    scores, fractions, loadings, *_ = principal_components(x, True)
    assert np.isfinite(scores).all()
    assert fractions[0] == pytest.approx(1)
    assert np.all(scores[:, 1] == 0)
    assert np.all(loadings[:, 1] == 0)
    assert party_separation(scores, [100, 100, 200, 200]) == pytest.approx(1)


@pytest.mark.parametrize("x", [np.ones((4, 3)), np.array([[1., np.nan], [0., 1.]]), np.ones((1, 3))])
def test_pca_rejects_invalid_or_uninformative_input(x):
    with pytest.raises(ValueError):
        principal_components(x)


def test_pca_map_keeps_output_prefix_separate_from_member_labels(monkeypatch, tmp_path):
    import pandas as pd
    from congress_svd import pipeline
    coordinates = pd.DataFrame({"chamber": "Senate", "congress": 119,
        "icpsr": range(6), "party_code": [100] * 3 + [200] * 3,
        "bioname": [f"PERSON, Member{i}" for i in range(6)],
        "svd1": [-3., -2., -1., 1., 2., 3.], "svd2": [0., 1., -1., 1., -1., 0.]})
    baseline = pd.DataFrame({"chamber": ["Senate"], "congress": [119],
        "start_year": [2025], "end_year": [2026], "in_progress": [True]})
    captured = []
    def capture(fig, directory, name):
        captured.append((name, fig.axes[0].get_xlabel()))
        pipeline.plt.close(fig)
    monkeypatch.setattr(pipeline, "save_figure", capture)
    pipeline.plot_voting_maps(baseline, coordinates, tmp_path, method="PC", prefix="pca_covariance_")
    assert captured == [("pca_covariance_voting_maps", "PC 1")]
