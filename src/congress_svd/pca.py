"""Covariance and standardized PCA on the cached baseline voting matrices.

Uses the dual covariance eigendecomposition, independently of the SVD routine.
Run after the main pipeline: python -m congress_svd.pca --root .
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import eigh, orthogonal_procrustes
from scipy.stats import spearmanr

from .analysis import prepare_matrix, party_separation, rank_voting_profiles
from .data import read_tables


def principal_components(matrix, standardize=False):
    """Return scores, variance ratios, loadings, eigenvalues, and column scales.

    Rows are members; columns are votes. Always center. Optional sample-standard
    deviation scaling follows imputation. The member Gram matrix avoids a huge
    vote-by-vote covariance matrix. No party labels enter this calculation.
    """
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError("PCA requires a finite matrix with at least two rows and columns")
    x = x - x.mean(axis=0)
    scales = x.std(axis=0, ddof=1) if standardize else np.ones(x.shape[1])
    scales = np.where(scales > 1e-12, scales, 1.0)
    x = x / scales
    values, vectors = eigh(x @ x.T / (len(x) - 1), check_finite=True)
    order = np.argsort(values)[::-1][:min(x.shape)]
    values, vectors = values[order], vectors[:, order]
    if values[0] <= 1e-12:
        raise ValueError("Matrix has no voting variation")
    # Covariance squaring makes the numerical null space less accurate than SVD.
    values[values < np.finfo(float).eps * max(x.shape) * values[0]] = 0.0
    singular = np.sqrt(values[:2] * (len(x) - 1))
    loadings = np.zeros((2, x.shape[1]))
    for k in range(2):
        if singular[k] > 0:
            loadings[k] = x.T @ vectors[:, k] / singular[k]
        sign = 1 if loadings[k, np.argmax(abs(loadings[k]))] >= 0 else -1
        vectors[:, k] *= sign
        loadings[k] *= sign
    scores = vectors[:, :2] * singular
    return scores, values / values.sum(), loadings, values, scales


def plot_comparison(baseline, metrics, directory):
    from .pipeline import plt, COLORS, save_figure
    chambers = sorted(baseline.chamber.unique())
    fig, axes = plt.subplots(2, len(chambers), figsize=(6 * len(chambers), 8), squeeze=False, layout="constrained")
    styles = [("svd", "Centered SVD", "-"), ("covariance", "PCA: covariance", "--"),
              ("standardized", "PCA: standardized votes", ":")]
    for col, chamber in enumerate(chambers):
        for method, label, style in styles:
            frame = baseline if method == "svd" else metrics[metrics.method == method]
            frame = frame[frame.chamber == chamber].sort_values("congress")
            for row, metric in enumerate(["party_separation", "top2_energy"]):
                ax = axes[row, col]
                ax.plot(frame.start_year, frame[metric], style, lw=2, label=label,
                        color={"svd": "#26323b", "covariance": COLORS[chamber], "standardized": "#8755a0"}[method])
                partial = frame[frame.in_progress]
                ax.scatter(partial.start_year, partial[metric], facecolors="#faf9f5", edgecolors="#26323b", zorder=5)
                ax.set(xlabel="Congress start year", ylim=(0, 1.03))
                ax.grid(alpha=.15)
        axes[0, col].set_title(chamber)
    axes[0, 0].set_ylabel("Party separation (0–1)")
    axes[1, 0].set_ylabel("Variance captured by first two components")
    axes[0, -1].legend(fontsize=8, frameon=False)
    fig.suptitle("PCA and SVD: equivalent baseline, different vote weighting", fontsize=16)
    fig.supxlabel("Covariance PCA overlaps centered SVD. Standardized PCA changes the input weights. Open markers: incomplete term.", fontsize=9)
    save_figure(fig, directory, "pca_svd_comparison")


def run_pca(root):
    root = Path(root)
    out = root / "data" / "processed"
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    # Bind the new analysis to exactly the source snapshot used by SVD.
    for source in manifest["sources"]:
        path = root / "data" / "raw" / source["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Source snapshot mismatch: {path}")
    baseline = pd.read_csv(out / "metrics.csv").query("spec == 'baseline'")
    svd_coordinates = pd.read_csv(out / "member_coordinates.csv")
    rows, coordinates, spectra, all_loadings, comparisons = [], [], [], [], []
    for _, context in baseline.iterrows():
        chamber, congress = context.chamber, int(context.congress)
        tables = read_tables(congress, chamber, root / "data" / "raw")
        rolls = tables["rollcalls"]
        rolls = rolls[pd.to_datetime(rolls.date) <= pd.Timestamp(manifest["as_of"])]
        votes = tables["votes"][tables["votes"].rollnumber.isin(rolls.rollnumber)]
        matrix, raw, roster, audit = prepare_matrix(votes, tables["members"])
        reference = svd_coordinates.query("chamber == @chamber and congress == @congress").set_index("icpsr")
        if set(reference.index) != set(roster.index) or audit["rollcalls_retained"] != context.rollcalls_retained:
            raise ValueError("PCA and saved SVD populations do not match; rebuild the main pipeline")
        reference_scores = reference.loc[roster.index, ["svd1", "svd2"]].to_numpy()
        identifiers = {k: context[k] for k in ["chamber", "congress", "start_year", "end_year", "in_progress", "latest_vote_date"]}
        for method in ["covariance", "standardized"]:
            scores, fractions, loadings, variance, scales = principal_components(matrix, method == "standardized")
            result = context.to_dict()
            result.pop("abs_spearman_svd1_nominate", None)
            valid = roster.nominate_dim1.notna().to_numpy()
            result.update(method=method, party_separation=party_separation(scores, roster.party_code),
                          component1_energy=float(fractions[0]), top2_energy=float(fractions[:2].sum()),
                          abs_spearman_pc1_nominate=float(abs(spearmanr(scores[valid, 0], roster.nominate_dim1.to_numpy()[valid]).statistic)))
            rows.append(result)
            coordinates.append(roster.reset_index().assign(pc1=scores[:, 0], pc2=scores[:, 1], method=method, **identifiers))
            spectra.extend([{**identifiers, "method": method, "component": k + 1,
                             "explained_variance": float(v), "explained_variance_ratio": float(fractions[k])}
                            for k, v in enumerate(variance)])
            loading = pd.DataFrame({"rollnumber": raw.columns, "pc1_loading": loadings[0],
                                    "pc2_loading": loadings[1], "column_scale": scales})
            all_loadings.append(loading.merge(rolls, on="rollnumber", validate="one_to_one").assign(method=method))
            rotation, _ = orthogonal_procrustes(scores, reference_scores)
            relative_error = np.linalg.norm(scores @ rotation - reference_scores) / np.linalg.norm(reference_scores)
            difference = result["party_separation"] - context.party_separation
            comparisons.append({**identifiers, "method": method, "aligned_score_relative_error": relative_error,
                                "party_separation_difference": difference,
                                "top2_variance_difference": result["top2_energy"] - context.top2_energy})
            if method == "covariance" and (relative_error > 1e-8 or abs(difference) > 1e-8):
                raise ValueError("Covariance PCA does not reproduce centered SVD; inspect data and implementation")
        print(f"PCA {chamber} {congress}: covariance and standardized fits complete", flush=True)
    metrics = pd.DataFrame(rows)
    members = pd.concat(coordinates, ignore_index=True)
    comparison = pd.DataFrame(comparisons)
    profile_frames = []
    for method, group in members.groupby("method"):
        compatible = group.rename(columns={"pc1": "svd1", "pc2": "svd2"})
        profiles = rank_voting_profiles(compatible).rename(columns={"svd1": "pc1", "svd2": "pc2", "oriented_svd1": "oriented_pc1"})
        profile_frames.append(profiles)
    metrics.to_csv(out / "pca_metrics.csv", index=False)
    members.to_csv(out / "pca_member_coordinates.csv", index=False)
    pd.DataFrame(spectra).to_csv(out / "pca_spectrum.csv", index=False)
    pd.concat(all_loadings, ignore_index=True).to_csv(out / "pca_rollcall_loadings.csv", index=False)
    pd.concat(profile_frames, ignore_index=True).to_csv(out / "pca_voting_profiles.csv", index=False)
    comparison.to_csv(out / "pca_svd_comparison.csv", index=False)
    (out / "pca_manifest.json").write_text(json.dumps({
        "as_of": manifest["as_of"], "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "methods": ["covariance", "standardized"], "solver": "scipy.linalg.eigh on centered member Gram matrix / (n - 1)",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "preprocessing": "Same members, votes, and mean imputation as baseline SVD; optional ddof=1 scaling after imputation",
        "reference_hashes": {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                             for name in ["metrics.csv", "member_coordinates.csv"]},
        "max_covariance_aligned_relative_error": float(comparison.query("method == 'covariance'").aligned_score_relative_error.max())
    }, indent=2) + "\n")
    from .pipeline import plot_voting_maps, plt
    directory = root / "reports" / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#faf9f5", "axes.facecolor": "#faf9f5"})
    for method, group in members.groupby("method"):
        for mode in ["overview", "outer_extreme", "own_party_outlier", "closest_opposite"]:
            plot_voting_maps(metrics[metrics.method == method], group.rename(columns={"pc1": "svd1", "pc2": "svd2"}),
                             directory, mode, method="PC" if method == "covariance" else "Standardized PC",
                             prefix=f"pca_{method}_")
    plot_comparison(baseline, metrics, directory)
    return metrics, comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    run_pca(parser.parse_args().root)
