"""Draw Fig 5, Fig 6, Fig 8, S1 Fig B and S1 Fig C of the paper.

The figures are drawn from the published supporting data and the aggregate results in
`results/`, so no study data are needed:

    Fig 5    results/74_four_class_loso_error_analysis/confusion_long.csv and context_contrasts.csv
    Fig 6    S2_Data.csv (child-by-activity predictions)
    Fig 8    S1_Data.csv (child-level macro-F1) and S2_Data.csv
    S1 Fig B S1_Data.csv and S2_Data.csv
    S1 Fig C S4_Data.zip (duration_child_class_model.csv, duration_class_summary.csv)

    python paper_tools/render_result_figures.py --supporting <folder with S1_Data.csv, S2_Data.csv, S4_Data.zip> \
        --output figures

Each figure is written as PDF, PNG and LZW-compressed TIFF at 400 dpi. Children are named by the
pseudonyms of the supporting data (P01-P48). The plotting code is the code used for the
submitted figures; the axis labels give the full name of the primary configuration
(HARNet5 + MS-TCN++), as in the submitted figures. S1 Fig C uses the plotting code of script 88,
which draws the same figure from the study outputs.

The activity summaries behind Fig 6 and Fig 8B are recomputed from S2 Data: for every activity,
the children with at least 20 evaluated timestamps of that activity ("supported_n20") are
averaged with equal weight. With `--check`, the tool confirms that this reproduces
results/80_subject_fine_activity_error_analysis/activity_summary.csv.
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = "HARNet5+MS-TCN++"
NAMES = ["CARRIED", "SED", "LPA", "MVPA"]
FONT = {"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8.5, "axes.labelsize": 8.5,
        "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42}


def save(fig, folder: Path, stem: str) -> None:
    fig.savefig(folder / f"{stem}.pdf", facecolor="white")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=400, facecolor="white")
    buffer.seek(0)
    with Image.open(buffer) as image:
        rgb = image.convert("RGB")
        rgb.save(folder / f"{stem}.tif", compression="tiff_lzw", dpi=(400, 400))
        rgb.save(folder / f"{stem}.png", dpi=(400, 400))
    plt.close(fig)


def activity_summary(s2: pd.DataFrame) -> pd.DataFrame:
    """Equal-child activity summaries over children with at least 20 evaluated timestamps."""
    labels = s2[["model", "fine_label", "fine_activity", "parent_group"]].drop_duplicates()
    supported = s2[s2.supported_n20]
    grouped = supported.groupby(["model", "fine_label"])
    summary = pd.DataFrame({
        "eligible_children_n20": grouped.size(),
        "median": grouped.group_recall.median(),
        "q25": grouped.group_recall.quantile(0.25),
        "q75": grouped.group_recall.quantile(0.75),
        **{f"child_mean_predicted_{name}": grouped[f"rate_{name}"].mean() for name in NAMES},
    }).reset_index()
    summary = labels.merge(summary, on=["model", "fine_label"], how="left")
    summary["eligible_children_n20"] = summary.eligible_children_n20.fillna(0).astype(int)
    summary["iqr"] = summary.q75 - summary.q25
    return summary


def check_activity_summary(summary: pd.DataFrame, reference: Path) -> None:
    ref = pd.read_csv(reference)
    columns = ["eligible_children_n20", "median", "q25", "q75", "iqr"] + [f"child_mean_predicted_{n}" for n in NAMES]
    merged = summary.merge(ref[["model", "fine_label"] + columns], on=["model", "fine_label"], suffixes=("", "_ref"))
    assert len(merged) == len(ref), "activity rows differ"
    for column in columns:
        a, b = merged[column].to_numpy(float), merged[column + "_ref"].to_numpy(float)
        assert np.allclose(a, b, atol=1e-12, equal_nan=True), column
    print(f"S2 Data reproduce {reference.relative_to(ROOT) if reference.is_relative_to(ROOT) else reference}")


def figure5(results: Path, folder: Path) -> None:
    analysis = results / "74_four_class_loso_error_analysis"
    conf = pd.read_csv(analysis / "confusion_long.csv")
    conf = conf[conf.model.eq(PRIMARY)]
    a = conf.pivot(index="true_id", columns="predicted_id", values="child_mean_row_rate").to_numpy() * 100
    contexts = pd.read_csv(analysis / "context_contrasts.csv")
    contexts = contexts[contexts.model.eq(PRIMARY)]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.5), gridspec_kw={"width_ratios": [1, 1.2]})
    axes[0].imshow(a, vmin=0, vmax=100, cmap="Blues")
    for i in range(4):
        for j in range(4):
            axes[0].text(j, i, f"{a[i, j]:.1f}", ha="center", va="center", color="white" if a[i, j] > 55 else "#193448")
    axes[0].set_xticks(range(4), NAMES, rotation=25, ha="right")
    axes[0].set_yticks(range(4), NAMES)
    axes[0].set(xlabel="Predicted group", ylabel="Annotated group", title="A  Child-mean prediction rates (%)")
    labels = ["Near vs far group boundary", "Mixed vs pure 5-second window", "Short vs long annotated bout"]
    for y, (label, r) in enumerate(zip(labels, contexts.itertuples())):
        x = r.child_class_standardized_difference * 100
        axes[1].errorbar(x, y, xerr=[[x - r.ci_lo * 100], [r.ci_hi * 100 - x]], fmt="o", color="#087f8c", capsize=3)
        axes[1].text(1, y - 0.23, label, va="bottom", fontsize=8)
    axes[1].set_yticks([])
    axes[1].set(xlim=(0, 38), ylim=(2.5, -0.6), xlabel="Error-rate difference (percentage points)",
                title="B  Within-child, within-group contrasts")
    axes[1].axvline(0, color="#aaa", lw=0.8)
    axes[1].grid(axis="x", alpha=0.15)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.23, top=0.88, wspace=0.42)
    save(fig, folder, "Fig5")


def figure6(activity: pd.DataFrame, folder: Path) -> None:
    a = activity[activity.model.eq(PRIMARY)].copy()
    a["order"] = a.parent_group.map(dict(zip(NAMES, range(4))))
    a = a.sort_values(["order", "fine_label"])
    matrix = a[[f"child_mean_predicted_{n}" for n in NAMES]].to_numpy() * 100
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#ddd")
    im = ax.imshow(matrix, vmin=0, vmax=100, cmap=cmap, aspect="auto")
    for i in range(len(a)):
        for j in range(4):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center",
                        color="white" if matrix[i, j] > 60 else "#17364b", fontsize=8)
    labels = [f"F{r.fine_label:02}  {r.fine_activity} ({r.parent_group}; n={r.eligible_children_n20})"
              + (" *" if r.eligible_children_n20 < 6 else "") for r in a.itertuples()]
    ax.set_yticks(range(len(a)), labels)
    ax.set_xticks(range(4), NAMES)
    ax.set_xlabel("Predicted group")
    fig.subplots_adjust(left=0.44, right=0.88, top=0.98, bottom=0.08)
    cax = fig.add_axes([0.90, 0.25, 0.022, 0.5])
    fig.colorbar(im, cax=cax, label="Equal-child prediction rate (%)")
    save(fig, folder, "Fig6")


def figure8(s1: pd.DataFrame, activity: pd.DataFrame, folder: Path) -> None:
    p = s1.pivot(index="participant", columns="model", values="macro_f1")
    delta = p[PRIMARY] - p["HARNet5 pretrained"]
    a = activity[activity.model.eq(PRIMARY) & activity.eligible_children_n20.ge(6)].nlargest(8, "iqr")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.2))
    axes[0].scatter(p["HARNet5 pretrained"], p[PRIMARY], s=18, c=np.where(delta >= 0, "#087f8c", "#c07827"))
    axes[0].plot([0.3, 0.95], [0.3, 0.95], ls="--", color="#aaa", lw=0.8)
    axes[0].set(xlim=(0.3, 0.95), ylim=(0.3, 0.95), xlabel="HARNet5 macro-F1",
                ylabel="HARNet5 + MS-TCN++ macro-F1", title="A  Paired child performance")
    worst = p[PRIMARY].idxmin()
    axes[0].annotate(worst, (p.loc[worst, "HARNet5 pretrained"], p.loc[worst, PRIMARY]), xytext=(5, -9),
                     textcoords="offset points", fontsize=8)
    y = np.arange(len(a))
    axes[1].hlines(y, a.q25, a.q75, color="#83b0cf", lw=5)
    axes[1].scatter(a["median"], y, color="#19384e", s=15, zorder=3)
    names = {"held by adult": "Held by adult", "supported walking": "Supported\nwalking",
             "sit down (stand to sit)": "Sit down", "set down": "Set down", "climb up": "Climb up",
             "crawl": "Crawl", "picked up": "Picked up", "kneeling": "Kneeling"}
    axes[1].set_yticks(y, [names.get(r.fine_activity, r.fine_activity) for r in a.itertuples()])
    axes[1].invert_yaxis()
    axes[1].set(xlim=(0, 1), xlabel="Four-group parent recall", title="B  Between-child activity variation")
    for ax in axes:
        ax.grid(axis="x", alpha=0.15)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.15, top=0.90, wspace=0.56)
    save(fig, folder, "Fig8")


def s1_figure_b(s1: pd.DataFrame, s2: pd.DataFrame, folder: Path) -> None:
    primary = s2[s2.model.eq(PRIMARY)]
    children = s1[s1.model.eq(PRIMARY)].sort_values("macro_f1").participant.tolist()
    fine = sorted(primary.fine_label.unique())
    v = primary.pivot(index="participant", columns="fine_label", values="group_recall").loc[children, fine]
    n = primary.pivot(index="participant", columns="fine_label", values="timestamps").loc[children, fine]
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#ddd")
    fig, ax = plt.subplots(figsize=(7.5, 8.5))
    im = ax.imshow(v.where(n >= 20), vmin=0, vmax=1, cmap=cmap, aspect="auto")
    ix = np.argwhere(((n > 0) & (n < 20)).to_numpy())
    ax.scatter(ix[:, 1], ix[:, 0], marker="x", color="#777", s=5, lw=0.5)
    ax.set_yticks(range(len(children)), children)
    ax.set_xticks(range(len(fine)), [f"F{x:02}" for x in fine], rotation=90)
    ax.set(xlabel="Fine-annotation ID (definitions in Table C)",
           ylabel="Participant (ordered by HARNet5 + MS-TCN++ macro-F1)")
    fig.subplots_adjust(left=0.10, right=0.88, bottom=0.10, top=0.99)
    cax = fig.add_axes([0.91, 0.25, 0.02, 0.5])
    fig.colorbar(im, cax=cax, label="Four-group parent recall")
    save(fig, folder, "S1_FigB")


def s1_figure_c(supporting: Path, folder: Path) -> None:
    """Bland-Altman plots of group duration for HARNet5 + MS-TCN++ (plotting code of script 88)."""
    with zipfile.ZipFile(supporting / "S4_Data.zip") as archive:
        duration = pd.read_csv(io.BytesIO(archive.read("duration_child_class_model.csv")))
        summary = pd.read_csv(io.BytesIO(archive.read("duration_class_summary.csv")))
    with plt.style.context("default"):
        fig, axes = plt.subplots(2, 2, figsize=(9, 7.2))
        for ax, label in zip(axes.flat, NAMES):
            g = duration[duration.model.eq(PRIMARY) & duration.group.eq(label)]
            row = summary[summary.model.eq(PRIMARY) & summary.group.eq(label)].iloc[0]
            ax.scatter((g.reference_minutes + g.predicted_minutes) / 2, g.signed_error_minutes, s=22, alpha=0.8, color="#3977b6")
            ax.axhline(0, color=".6", lw=0.6)
            ax.axhline(row.signed_error_minutes, color="black", lw=1, label="Mean bias")
            ax.axhline(row.loa_low_minutes, color="#b25c3b", ls="--", lw=1, label="Bias +/- 1.96 SD")
            ax.axhline(row.loa_high_minutes, color="#b25c3b", ls="--", lw=1)
            ax.set_title(label)
            ax.set_xlabel("Mean reference and predicted duration (min)")
            ax.set_ylabel("Predicted minus reference (min)")
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / "S1_FigC.pdf", bbox_inches="tight")
        fig.savefig(folder / "S1_FigC.png", dpi=400, bbox_inches="tight")
        fig.savefig(folder / "S1_FigC.tif", dpi=400, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--supporting", type=Path, required=True,
                        help="folder holding S1_Data.csv, S2_Data.csv and S4_Data.zip")
    parser.add_argument("--results", type=Path, default=ROOT / "results",
                        help="aggregate results (default: results/); an experiment root also works")
    parser.add_argument("--output", type=Path, default=Path("figures"))
    parser.add_argument("--check", action="store_true",
                        help="confirm that S2 Data reproduce the activity summary in --results")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    s1_figure_c(args.supporting, args.output)
    plt.rcParams.update(FONT)
    s1 = pd.read_csv(args.supporting / "S1_Data.csv")
    s2 = pd.read_csv(args.supporting / "S2_Data.csv")
    assert s1.participant.nunique() == 48 and s2.participant.nunique() == 48
    activity = activity_summary(s2)
    if args.check:
        check_activity_summary(activity, args.results / "80_subject_fine_activity_error_analysis" / "activity_summary.csv")
    figure5(args.results, args.output)
    figure6(activity, args.output)
    figure8(s1, activity, args.output)
    s1_figure_b(s1, s2, args.output)
    print(f"Wrote Fig5, Fig6, Fig8, S1_FigB and S1_FigC to {args.output}")


if __name__ == "__main__":
    main()
