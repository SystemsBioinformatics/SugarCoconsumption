# ─────────────────────────────────────────────────────────────────────────────
# make_figs_bigfont.py
#
# Standalone regeneration of two THREE-SUGAR figures:
#   1. KO frequency (aerobic + anaerobic)  - y-axis shows the reaction ID
#      only; the subsystem is conveyed by bar colour and the legend.
#   2. Dominant metabolic module per sugar - unchanged except font size.
#
# All font sizes are the originals in plots.py + 1.5 pt.
#
# Reads existing results only; imports plots.py / config.py / model_setup.py
# but modifies nothing. Writes new *_bigfont.png files, leaving the original
# figures in place.
# ─────────────────────────────────────────────────────────────────────────────

import os
import pickle

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import PASTEL_PALETTE, COLORS_MOD, SUGARS, MODULES
from plots import ko_frequency_df, build_merged_remeijer
from model_setup import model, model_anaerobic

SOLS = {"Aerobic": "results/combined_solutions_aerobic.pkl",
        "Anaerobic": "results/combined_solutions_anaerobic.pkl"}
LEX  = {"Aerobic": "results/lex_summary_aerobic.csv",
        "Anaerobic": "results/lex_summary_anaerobic.csv"}
REM  = {"Aerobic": "results/aero_remeijer_summary.csv",
        "Anaerobic": "results/ana_remeijer_summary.csv"}
MODELS = {"Aerobic": model, "Anaerobic": model_anaerobic}
FIG_DIR = "results/figures"
TOP_N   = 20

BUMP = 2.5                 # font increase, pt
F = lambda base: base + BUMP

# The reaction IDs on the y-axis of the KO-frequency figures carry the most
# information and were the hardest to read, so they get their own larger
# size rather than the global bump.
FS_KO_YTICK = 14.0

# The two panels together use 13 distinct subsystems but config.PASTEL_PALETTE
# holds 8 colours. Keep all 8 unchanged and extend with 5 more in the same
# pastel register (unused hues, matched saturation/lightness) so that every
# subsystem gets its own colour and the mapping can be shared across panels.
PALETTE_EXT = list(PASTEL_PALETTE) + [
    "#a5ffd6",   # mint
    "#d9b8ff",   # light purple
    "#ffb8d9",   # pink
    "#d6ff8b",   # yellow-green
    "#8bd9c4",   # teal
]


def shared_subsystem_colors(tops):
    """One subsystem -> colour mapping shared by every panel.

    `tops` is an ordered list of the per-panel top-N tables. Union order is
    aerobic-first, so the aerobic panel keeps the colours it already had.
    """
    union = []
    for t in tops:
        for sub in t["subsystem"]:
            if sub not in union:
                union.append(sub)
    if len(union) > len(PALETTE_EXT):
        print(f"  WARNING: {len(union)} subsystems but "
              f"{len(PALETTE_EXT)} colours - some will repeat")
    return {s: PALETTE_EXT[i % len(PALETTE_EXT)] for i, s in enumerate(union)}


def plot_ko_frequency_big(top, cmap, condition):
    subs = list(dict.fromkeys(top["subsystem"]))

    fig, ax = plt.subplots(figsize=(8, 7), facecolor="white")
    ax.barh(range(len(top)), top["fraction"],
            color=[cmap[s] for s in top["subsystem"]], alpha=0.95,
            edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(top)))
    # reaction ID only; subsystem is shown by colour
    ax.set_yticklabels(top["ko"], fontsize=FS_KO_YTICK)
    ax.set_xlabel("Fraction of designs with KO", fontsize=F(10))
    ax.set_title(condition, fontsize=F(12), fontweight="bold")
    ax.set_xlim(0, 1.05)
    # legend below the axes: keeps the full plot width for the bars and
    # never occludes one
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cmap[s],
                                     alpha=0.95, label=s) for s in subs],
              fontsize=F(7), loc="upper center", bbox_to_anchor=(0.5, -0.09),
              ncol=2, framealpha=0.9, edgecolor="lightgray")
    ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
    ax.grid(True, axis="x", alpha=0.2, linewidth=0.5)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"ko_frequency_{condition.lower()}_bigfont.png")
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_sugar_dominant_module_big(df_aero, df_ana):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), facecolor="white")
    for ax, (df, condition) in zip(axes, [(df_aero, "Aerobic"),
                                          (df_ana,  "Anaerobic")]):
        x, total = np.arange(len(SUGARS)), len(df)
        fracs = {}
        for sugar, _ in SUGARS:
            dest = df.apply(lambda row: max("eCAT", "pCAT", "ANA",
                            key=lambda m: row.get(f"frac_{sugar}_{m}", 0)),
                            axis=1).value_counts()
            fracs[sugar] = {m: dest.get(m, 0) / total for m in MODULES}

        bottoms = np.zeros(len(SUGARS))
        for mod in MODULES:
            vals = [fracs[s][mod] for s, _ in SUGARS]
            ax.bar(x, vals, bottom=bottoms, color=COLORS_MOD[mod], label=mod,
                   alpha=0.9, edgecolor="white", linewidth=0.8)
            for i, (v, b) in enumerate(zip(vals, bottoms)):
                if v > 0.10:
                    ax.text(i, b + v / 2, f"{v*100:.0f}%", ha="center",
                            va="center", fontsize=F(9), color="white",
                            fontweight="bold")
            bottoms += np.array(vals)

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in SUGARS], fontsize=F(10))
        ax.set_ylabel("Fraction of designs", fontsize=F(10))
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{condition} (n={total})",
                     fontsize=F(10), fontweight="bold")
        ax.set_facecolor("white")
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)

    fig.legend(handles=[mpatches.Patch(color=COLORS_MOD[m], alpha=0.9,
                                       label=m) for m in MODULES],
               fontsize=F(9), loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.08), framealpha=0.9,
               edgecolor="lightgray")
    plt.suptitle("Dominant metabolic module per sugar across candidate designs",
                 fontsize=F(13))
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "sugar_dominant_module_bigfont.png")
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out}")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    merged, tops = {}, {}
    for cond in ("Aerobic", "Anaerobic"):
        with open(SOLS[cond], "rb") as f:
            designs = pickle.load(f).get_reaction_sd()
        rxn_sub = {r.id: (getattr(r, "subsystem", "") or "Unknown")
                   for r in MODELS[cond].reactions}
        tops[cond] = ko_frequency_df(designs, rxn_sub,
                                     len(designs)).head(TOP_N)
        print(f"{cond}: {len(designs)} designs")
        merged[cond] = build_merged_remeijer(pd.read_csv(REM[cond]),
                                             pd.read_csv(LEX[cond]))

    cmap = shared_subsystem_colors([tops["Aerobic"], tops["Anaerobic"]])
    print(f"\nshared colour mapping over {len(cmap)} subsystems")
    for cond in ("Aerobic", "Anaerobic"):
        plot_ko_frequency_big(tops[cond], cmap, cond)
    print()
    plot_sugar_dominant_module_big(merged["Aerobic"], merged["Anaerobic"])
    print("\nDone.")
