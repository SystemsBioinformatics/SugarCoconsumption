# ─────────────────────────────────────────────────────────────────────────────
# make_distribution_figs.py
#
# Two alternative renderings of the THREE-SUGAR ranked-candidate figure.
#
#   1. distribution_bydesign_*.png
#        x = number of designs (ranked by ascending balance score)
#        y = total interventions (KIs + KOs)        <- the KO/KI counts
#        colour = co-consumption balance score
#
#   2. distribution_hist_*.png
#        x = balance score (%), linear and evenly binned
#        y = number of designs
#        colour = balance score
#
# Both use the pipeline's two existing palettes: aerobic = VIRIDIS_QUANT
# forward, anaerobic = reversed (plots.py CMAP_AERO / CMAP_ANA), so the two
# conditions stay visually distinct despite their different score ranges.
#
# Reads only results/lex_summary_*.csv. No model is loaded and nothing in
# the pipeline is modified.
# ─────────────────────────────────────────────────────────────────────────────

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from config import VIRIDIS_QUANT

LEX = {"Aerobic":   "results/lex_summary_aerobic.csv",
       "Anaerobic": "results/lex_summary_anaerobic.csv"}
FIG_DIR   = "results/figures"
THRESHOLD = 0.05
# the aerobic design analysed in detail (run_pipeline.py DESIGN_INDEX)
SELECTED = {"Aerobic": 454, "Anaerobic": None}

# The two palettes used for the original thesis figure. These are NOT a
# forward/reverse pair - they are different gradients:
#   aerobic   - the `viridis_quant` list defined in
#               co_consumption_3_sugars_small_model.ipynb (purple -> teal
#               -> green -> yellow)
#   anaerobic - config.VIRIDIS_QUANT (purple -> pink -> orange -> yellow)
VIRIDIS_QUANT_NB = ["#875b92", "#8780b0", "#799db6",
                    "#7cd0a8", "#b7e585", "#feef71"]

CMAPS = {
    "Aerobic":   mcolors.LinearSegmentedColormap.from_list(
        "cmap_aero", VIRIDIS_QUANT_NB, N=400),
    "Anaerobic": mcolors.LinearSegmentedColormap.from_list(
        "cmap_ana", VIRIDIS_QUANT, N=400),
}

FS_TICK, FS_LABEL, FS_TITLE, FS_ANNOT = 12.5, 13.5, 14.5, 11.5


def _prep(df):
    d = df[df["feasible"]].copy()
    d["n_interventions"] = d["n_kis"] + d["n_kos"]
    d["score_pct"] = d["balance_score_min"] * 100
    return d.sort_values("score_pct").reset_index(drop=True)


def _colorbar(ax, cmap, norm):
    cb = ax.figure.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm),
                            ax=ax, pad=0.02)
    cb.set_label("Balance score (%)", fontsize=FS_LABEL - 1)
    cb.ax.tick_params(labelsize=FS_TICK - 1)


def _finish(ax, condition, xlabel, ylabel):
    ax.set_xlabel(xlabel, fontsize=FS_LABEL)
    ax.set_ylabel(ylabel, fontsize=FS_LABEL)
    ax.set_title(condition, fontsize=FS_TITLE, fontweight="bold")
    ax.tick_params(labelsize=FS_TICK)
    ax.grid(True, axis="y", alpha=0.2, linewidth=0.5)
    ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)


def plot_by_design(df, condition, ax):
    """x = number of designs, y = interventions, colour = score."""
    d = _prep(df)
    smax = d["score_pct"].max()
    n_above = int((d["balance_score_min"] >= THRESHOLD).sum())
    n_below = len(d) - n_above

    cmap, norm = CMAPS[condition], mcolors.Normalize(vmin=0, vmax=smax)
    colors = [cmap(norm(v)) for v in d["score_pct"]]

    ax.bar(np.arange(len(d)), d["n_interventions"], width=1.0,
           color=colors, edgecolor=colors, linewidth=0.0, zorder=2)

    ymax = ax.get_ylim()[1]
    if n_above:
        cut = int((d["balance_score_min"] >= THRESHOLD).idxmax())
        ax.axvline(cut, color="black", linestyle="--", linewidth=1, zorder=3)
        ax.text(cut + len(d) * 0.012, ymax * 0.97,
                f"{THRESHOLD*100:.0f}% threshold", rotation=90,
                va="top", ha="left", fontsize=FS_ANNOT)
        ax.text(cut - len(d) * 0.02, ymax * 0.97, f"n = {n_below}",
                ha="right", va="top", fontsize=FS_ANNOT)
        ax.text(len(d) * 0.99, ymax * 0.97, f"n = {n_above}",
                ha="right", va="top", fontsize=FS_ANNOT)
    else:
        ax.text(len(d) * 0.99, ymax * 0.97,
                f"n = {n_below}  (none $\\geq$ {THRESHOLD*100:.0f}%)",
                ha="right", va="top", fontsize=FS_ANNOT)

    # outline and label the design analysed in detail
    sel = SELECTED.get(condition)
    if sel is not None and (d["design_index"] == sel).any():
        pos = int(d.index[d["design_index"] == sel][0])
        h   = float(d.loc[pos, "n_interventions"])
        ax.bar(pos, h, width=max(len(d) * 0.006, 1.0), color="none",
               edgecolor="black", linewidth=1.4, zorder=4)
        ax.annotate("Selected design",
                    xy=(pos, h), xytext=(pos - len(d) * 0.13, h + ymax * 0.17),
                    fontsize=FS_ANNOT, ha="right",
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.9),
                    zorder=5)
        print(f"      selected design {sel}: pos {pos}, "
              f"{int(h)} interventions, "
              f"{d.loc[pos, 'score_pct']:.1f}% balance")

    ax.set_xlim(-0.5, len(d) - 0.5)
    _colorbar(ax, cmap, norm)
    _finish(ax, condition, "Number of designs",
            "Total interventions\n(KIs + KOs)")
    print(f"  [by design] {condition}: {len(d)} feasible | {n_above} "
          f">= {THRESHOLD*100:.0f}% | interventions "
          f"{d['n_interventions'].min()}-{d['n_interventions'].max()}")


def plot_histogram(df, condition, ax, nbins=36):
    """x = balance score (%), y = number of designs, colour = score."""
    d = _prep(df)
    smax = d["score_pct"].max()
    n_above = int((d["balance_score_min"] >= THRESHOLD).sum())
    n_below = len(d) - n_above

    cmap, norm = CMAPS[condition], mcolors.Normalize(vmin=0, vmax=smax)
    counts, edges = np.histogram(d["score_pct"], bins=nbins, range=(0, smax))
    centers = (edges[:-1] + edges[1:]) / 2
    width   = (edges[1] - edges[0]) * 0.92

    ax.bar(centers, counts, width=width,
           color=[cmap(norm(c)) for c in centers],
           edgecolor="white", linewidth=0.4, zorder=2)

    xhi = max(smax * 1.04, THRESHOLD * 100 * 1.15)
    ymax = max(counts) * 1.18
    ax.set_xlim(0, xhi)
    ax.set_ylim(0, ymax)
    ax.axvline(THRESHOLD * 100, color="black", linestyle="--",
               linewidth=1, zorder=3)
    ax.text(THRESHOLD * 100 + xhi * 0.012, ymax * 0.97,
            f"{THRESHOLD*100:.0f}% threshold", rotation=90,
            va="top", ha="left", fontsize=FS_ANNOT)
    ax.text(THRESHOLD * 100 - xhi * 0.02, ymax * 0.97, f"n = {n_below}",
            ha="right", va="top", fontsize=FS_ANNOT)
    ax.text(xhi * 0.98, ymax * 0.97, f"n = {n_above}",
            ha="right", va="top", fontsize=FS_ANNOT)

    _colorbar(ax, cmap, norm)
    _finish(ax, condition, "Co-consumption balance score (%)",
            "Number of designs")
    print(f"  [histogram] {condition}: tallest bin {max(counts)}")


def render(fn, tag):
    data = {c: pd.read_csv(LEX[c]) for c in ("Aerobic", "Anaerobic")}
    for cond in ("Aerobic", "Anaerobic"):
        fig, ax = plt.subplots(figsize=(8, 4.6), facecolor="white")
        fn(data[cond], cond, ax)
        plt.tight_layout()
        out = f"{FIG_DIR}/distribution_{tag}_{cond.lower()}.png"
        plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  Saved: {out}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), facecolor="white")
    for ax, cond in zip(axes, ("Aerobic", "Anaerobic")):
        fn(data[cond], cond, ax)
    for ax, lbl in zip(axes, ("A", "B")):
        ax.text(-0.13, 1.07, lbl, transform=ax.transAxes,
                fontsize=16, fontweight="bold", va="top")
    plt.tight_layout()
    out = f"{FIG_DIR}/distribution_{tag}_combined.png"
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out}\n")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    print("1) x = number of designs, y = interventions")
    render(plot_by_design, "bydesign")
    print("2) histogram of balance score")
    render(plot_histogram, "hist")
