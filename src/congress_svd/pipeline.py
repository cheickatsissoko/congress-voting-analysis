"""Run the complete public-data workflow from the command line."""
import argparse
from dataclasses import asdict
from datetime import date
import json
import os
from pathlib import Path
import platform
import re

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".cache" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

from .analysis import SPECS, evaluate, rank_voting_extremes, rank_voting_profiles
from .data import download, read_tables

COLORS = {"House": "#146b78", "Senate": "#aa5c28"}
PARTIES = {100: ("Democratic", "#2878b5"), 200: ("Republican", "#cc534c")}


def save_figure(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(directory / f"{name}.svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_voting_maps(baseline, coordinates, directory, mode="overview", method="SVD", prefix=""):
    selected = sorted(set([int(baseline.congress.min()), 108, int(baseline.congress.max())]) & set(coordinates.congress))
    chambers = sorted(coordinates.chamber.unique())
    profiles = rank_voting_profiles(coordinates)
    labels = profiles.loc[profiles.category_rank == 1] if mode == "overview" else profiles.loc[profiles.category == mode]
    prefixes = {"outer_extreme": "E", "own_party_outlier": "O", "closest_opposite": "C"}
    fig, axes = plt.subplots(len(chambers), len(selected), figsize=(6 * len(selected), 3.6 * len(chambers) + .7), squeeze=False, layout="constrained")
    for i, chamber in enumerate(chambers):
        for j, congress in enumerate(selected):
            ax = axes[i, j]
            data = coordinates[(coordinates.chamber == chamber) & (coordinates.congress == congress)].copy()
            z = data[["svd1", "svd2"]].to_numpy(copy=True)
            z -= z.mean(axis=0)
            z /= np.sqrt(np.square(z).sum(axis=1).mean())
            # For presentation only: reflect dimension 1 to put Republicans on right.
            p = data.party_code.to_numpy()
            if z[p == 200, 0].mean() < z[p == 100, 0].mean():
                z[:, 0] *= -1
            for code in sorted(data.party_code.unique()):
                name, color = PARTIES.get(code, ("Other / independent", "#777777"))
                ax.scatter(*z[p == code].T, s=15 if chamber == "House" else 24, alpha=.7, color=color, label=name)
            # Side gutters keep labels legible without covering the point cloud.
            xmin, xmax = z[:, 0].min(), z[:, 0].max()
            ymin, ymax = z[:, 1].min(), z[:, 1].max()
            yrange = max(ymax - ymin, 0.5)
            ax.set_xlim(xmin - 1.5, xmax + 1.5)
            ax.set_ylim(ymin - .16 * yrange, ymax + .16 * yrange)
            if prefix:
                half_height = max(.66 * yrange, 1.5)
                ax.set_ylim((ymin + ymax) / 2 - half_height, (ymin + ymax) / 2 + half_height)
            panel_labels = labels[(labels.chamber == chamber) & (labels.congress == congress)]
            for party in (100, 200):
                chosen = panel_labels[panel_labels.party_code == party]
                positions = [int(np.flatnonzero(data.icpsr.to_numpy() == member_id)[0]) for member_id in chosen.icpsr.unique()]
                positions.sort(key=lambda pos: z[pos, 1])
                label_heights = np.linspace(.20, .80, len(positions)) if prefix else np.linspace(ymin + .18 * yrange, ymax - .18 * yrange, len(positions))
                for pos, text_y in zip(positions, label_heights):
                    surname, _, given = str(data.iloc[pos].bioname).partition(",")
                    surname = re.sub(r"\bMc([a-z])", lambda m: "Mc" + m[1].upper(), surname.title())
                    label = f"{given.strip().split()[0]} {surname}" if given.strip() else surname
                    roles = chosen.loc[chosen.icpsr == data.iloc[pos].icpsr, "category"]
                    if mode == "overview":
                        role_prefix = "/".join(sorted({prefixes[role] for role in roles}))
                        label = f"{role_prefix}: {label}"
                    color = PARTIES[party][1]
                    ax.scatter(*z[pos], s=66, facecolors="none", edgecolors=color, linewidths=1.5, zorder=5)
                    text_x = (-.16 if party == 100 else 1.04) if prefix else (xmin - 1.42 if party == 100 else xmax + 1.42)
                    alignment = ("right" if party == 100 else "left") if prefix else ("left" if party == 100 else "right")
                    if prefix:
                        label = label.replace(" ", "\n", 1) if ":" not in label else label.replace(": ", ":\n", 1)
                    ax.annotate(label, xy=z[pos], xytext=(text_x, text_y),
                                textcoords="axes fraction" if prefix else "data",
                                ha=alignment, va="center", color=color, fontsize=8 if prefix else 8.5,
                                bbox={"boxstyle": "round,pad=.18", "fc": "#faf9f5", "ec": "none", "alpha": .95},
                                arrowprops={"arrowstyle": "-", "color": color, "lw": .8}, zorder=6)
            row = baseline[(baseline.chamber == chamber) & (baseline.congress == congress)].iloc[0]
            qualifier = " · in progress" if row.in_progress else ""
            ax.set(title=f"{chamber} · {row.start_year}–{row.end_year}{qualifier}", xlabel=f"{method} 1", ylabel=f"{method} 2")
            if prefix:
                ax.set_ylabel("PC 2", rotation=0, fontsize=8)
                ax.yaxis.set_label_coords(-.04, 1.03)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=.12)
    # Identical display limits align panels while preserving equal x/y units.
    xlimits = [ax.get_xlim() for ax in axes.flat]
    ylimits = [ax.get_ylim() for ax in axes.flat]
    if not prefix:
        for ax in axes.flat:
            ax.set_xlim(min(x[0] for x in xlimits), max(x[1] for x in xlimits))
            ax.set_ylim(min(y[0] for y in ylimits), max(y[1] for y in ylimits))
    handles, labels = axes[-1, -1].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="outside lower center", ncol=3, frameon=False)
    titles = {
        "overview": ("Voting extremes, outliers, and cross-party proximity",
                     "Top one per party/category: E = outward SVD 1; O = farthest from own party centroid; C = closest to opposing party centroid"),
        "outer_extreme": ("Outer voting extremes", "Three per party: most outward positions on SVD 1"),
        "own_party_outlier": ("Who differs most from their own party?", "Three per party: greatest 2D distance from their own party centroid"),
        "closest_opposite": ("Who votes most similarly to the opposite party’s cluster?", "Three per party: smallest 2D distance to the opposing party centroid · Similarity is not proof of compromise")
    }
    title, subtitle = titles[mode]
    subtitle = subtitle.replace("SVD", method)
    note = "Each panel is independently fitted and scaled; rankings apply to retained members"
    if prefix:
        note += " · Axis limits vary by panel"
    fig.suptitle((f"{method}: " if prefix else "") + title + "\n" + subtitle + "\n" + note, fontsize=12)
    filenames = {"overview": "voting_maps", "outer_extreme": "voting_extremes",
                 "own_party_outlier": "voting_outliers", "closest_opposite": "voting_cross_party_proximity"}
    save_figure(fig, directory, prefix + filenames[mode])


def plot_results(metrics, coordinates, spectra, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.facecolor": "#faf9f5",
                         "axes.facecolor": "#faf9f5", "axes.labelcolor": "#26323b"})
    baseline = metrics.query("spec == 'baseline'")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for chamber, group in baseline.groupby("chamber"):
        group = group.sort_values("start_year")
        for ax, column in zip(axes, ["party_separation", "cross_party_agreement"]):
            complete = group[~group.in_progress]
            ax.plot(complete.start_year, complete[column], "o-", ms=3, lw=2, color=COLORS[chamber], label=chamber)
            partial = group[group.in_progress]
            if len(partial):
                last = pd.concat([complete.tail(1), partial])
                ax.plot(last.start_year, last[column], "--", color=COLORS[chamber], lw=1.5)
                ax.scatter(partial.start_year, partial[column], facecolors="none", edgecolors=COLORS[chamber], s=60)
            ax.set(xlabel="Congress start year", ylim=(0, 1.03))
            ax.grid(axis="y", alpha=.15)
    axes[0].set(title="Party separation in SVD space", ylabel="Between-party / total variation (0–1)")
    axes[1].set(title="Cross-party voting agreement", ylabel="Mean agreement on retained roll calls (0–1)")
    axes[0].legend(frameon=False)
    fig.suptitle("Congress through the lens of roll-call votes", fontsize=17, fontweight="bold")
    fig.supxlabel("Source: Voteview · Centered SVD · Open markers: incomplete term · Descriptive measures, not causal estimates", fontsize=9)
    save_figure(fig, directory, "polarization_over_time")

    chambers = sorted(coordinates.chamber.unique())
    for mode in ("overview", "outer_extreme", "own_party_outlier", "closest_opposite"):
        plot_voting_maps(baseline, coordinates, directory, mode)

    fig, axes = plt.subplots(1, len(chambers), figsize=(12, 4.7), squeeze=False, layout="constrained")
    for ax, chamber in zip(axes[0], chambers):
        for spec, g in metrics[metrics.chamber == chamber].groupby("spec"):
            g = g.sort_values("start_year")
            ax.plot(g.start_year, g.party_separation, lw=2 if spec == "baseline" else 1.3,
                    label=spec.replace("_", " "), alpha=.95 if spec == "baseline" else .7)
        ax.set(title=chamber, xlabel="Congress start year", ylabel="Party separation (0–1)", ylim=(0, 1.03))
        ax.grid(alpha=.12)
    axes[0, -1].legend(frameon=False, fontsize=8)
    fig.suptitle("Do the conclusions depend on preprocessing?", fontsize=16, fontweight="bold")
    fig.supxlabel("The latest term is incomplete. Different specifications can retain different members and roll calls.", fontsize=9)
    save_figure(fig, directory, "sensitivity")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for chamber, g in baseline.groupby("chamber"):
        axes[0].plot(g.start_year, g.nominate_gap_retained, "o-", ms=3, color=COLORS[chamber], label=chamber)
        axes[1].plot(g.start_year, g.top2_energy, "o-", ms=3, color=COLORS[chamber], label=chamber)
    axes[0].set(title="Benchmark: DW-NOMINATE party gap", xlabel="Congress start year", ylabel="Republican mean − Democratic mean")
    axes[1].set(title="How much variation do two dimensions capture?", xlabel="Congress start year", ylabel="Share of centered matrix energy", ylim=(0, 1.03))
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=.15)
    fig.suptitle("Check the interpretation, not just the picture", fontsize=16, fontweight="bold")
    fig.supxlabel("NOMINATE uses related roll-call data; agreement is convergent evidence, not independent validation. Latest term incomplete.", fontsize=9)
    save_figure(fig, directory, "validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=97)
    parser.add_argument("--end", type=int, default=119)
    parser.add_argument("--chambers", nargs="+", choices=["House", "Senate"], default=["House", "Senate"])
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--refresh", action="store_true", help="Redownload all inputs, including a live Congress")
    parser.add_argument("--offline", action="store_true", help="Use existing raw cache; never access network")
    args = parser.parse_args()
    if not 97 <= args.start <= args.end <= 119:
        parser.error("This study supports Congresses 97–119")
    if args.refresh and args.offline:
        parser.error("--refresh and --offline are mutually exclusive")
    raw = args.root / "data" / "raw"
    out = args.root / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    if args.offline:
        import hashlib
        records = []
        for chamber in args.chambers:
            for congress in range(args.start, args.end + 1):
                for kind in ("votes", "members", "rollcalls"):
                    stem = f"{chamber[0]}{congress:03d}_{kind}"
                    meta = json.loads((raw / f"{stem}.json").read_text())
                    if hashlib.sha256((raw / f"{stem}.csv").read_bytes()).hexdigest() != meta["sha256"]:
                        raise ValueError(f"Cache checksum mismatch: {stem}")
                    records.append(meta)
    else:
        print("Downloading or checking cached Voteview data…", flush=True)
        records = download(range(args.start, args.end + 1), args.chambers, raw, args.refresh)
    metrics, coordinates, spectra, loadings, code_audits = [], [], [], [], []
    for chamber in args.chambers:
        for congress in range(args.start, args.end + 1):
            tables = read_tables(congress, chamber, raw)
            rolls = tables["rollcalls"]
            dates = pd.to_datetime(rolls.date, errors="raise")
            rolls = rolls.loc[dates.dt.date <= args.as_of].copy()
            if rolls.empty:
                raise ValueError("No roll calls on or before the requested as-of date")
            votes = tables["votes"].loc[tables["votes"].rollnumber.isin(rolls.rollnumber)]
            start_year = 1789 + 2 * (congress - 1)
            context = {"chamber": chamber, "congress": congress, "start_year": start_year,
                       "end_year": start_year + 1,
                       "in_progress": args.as_of < date(start_year + 2, 1, 3),
                       "latest_vote_date": str(pd.to_datetime(rolls.date).max().date()),
                       "presidential_records_excluded_source": tables["presidential_records_excluded"],
                       "post_2026_election_rollcalls": int((pd.to_datetime(rolls.date) > pd.Timestamp("2026-11-03")).sum()) if congress == 119 else 0}
            counts = votes.cast_code.value_counts().sort_index()
            code_audits.extend([{**context, "cast_code": int(k), "count": int(v)} for k, v in counts.items()])
            for spec in SPECS:
                result, roster, energy, loading = evaluate(votes, tables["members"], spec)
                metrics.append({**context, **result})
                if spec.name == "baseline":
                    coordinates.append(roster.reset_index().assign(**context))
                    spectra.extend([{**context, "component": i + 1, "energy_fraction": float(e)} for i, e in enumerate(energy)])
                    loadings.append(loading.reset_index().merge(rolls, on="rollnumber", validate="one_to_one"))
            print(f"{chamber} {congress}: {len(votes):,} vote records; latest {context['latest_vote_date']}", flush=True)
    summary = pd.DataFrame(metrics)
    member_scores = pd.concat(coordinates, ignore_index=True)
    spectrum = pd.DataFrame(spectra)
    summary.to_csv(out / "metrics.csv", index=False)
    member_scores.to_csv(out / "member_coordinates.csv", index=False)
    rank_voting_extremes(member_scores).to_csv(out / "voting_extremes.csv", index=False)
    rank_voting_profiles(member_scores).to_csv(out / "voting_profiles.csv", index=False)
    spectrum.to_csv(out / "singular_spectrum.csv", index=False)
    pd.concat(loadings, ignore_index=True).to_csv(out / "rollcall_loadings.csv", index=False)
    pd.DataFrame(code_audits).to_csv(out / "cast_code_audit.csv", index=False)
    manifest = {"as_of": str(args.as_of), "start_congress": args.start, "end_congress": args.end,
                "chambers": args.chambers, "specifications": [asdict(s) for s in SPECS],
                "versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "pandas": pd.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
                "sources": records}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plot_results(summary, member_scores, spectrum, args.root / "reports" / "figures")
    from .pca import run_pca
    run_pca(args.root)
    print("Saved reproducible tables, source manifest, and figures.", flush=True)


if __name__ == "__main__":
    main()
