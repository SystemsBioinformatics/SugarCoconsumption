# ─────────────────────────────────────────────────────────────────────────────
# plots.py
# Generates all analysis figures.
#
# Can be run standalone or called from run_pipeline.py via plots.main().
# When run standalone, edit the paths at the top of this file.
#
# Inputs:
#   results/lex_summary_aerobic.csv
#   results/lex_summary_anaerobic.csv
#   results/combined_solutions_aerobic.pkl
#   results/combined_solutions_anaerobic.pkl
#   Results/designs/aero_remeijer_summary.csv  (optional)
#   Results/designs/ana_remeijer_summary.csv   (optional)
#
# Outputs:
#   results/figures/distribution_aerobic.png
#   results/figures/distribution_anaerobic.png
#   results/figures/ko_frequency_aerobic.png
#   results/figures/ko_frequency_anaerobic.png
#   results/figures/ki_usage.png
#   results/figures/sugar_dominant_module.png
# ─────────────────────────────────────────────────────────────────────────────

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from collections import Counter

from config import (
    VIRIDIS_QUANT, PASTEL_PALETTE,
    COLORS_MOD, KI_GROUP_COLORS, KI_GROUPS, KI_ORDER,
    SUGARS, MODULES,
)
from model_setup import model, model_anaerobic

# ── user settings (edit when running standalone) ──────────────────────────────
DESIGN_INDEX    = 454
SCORE_THRESHOLD = 0.05

# ── paths (edit when running standalone) ──────────────────────────────────────
LEX_AERO  = "results/lex_summary_aerobic.csv"
LEX_ANA   = "results/lex_summary_anaerobic.csv"
SOLS_AERO = "results/combined_solutions_aerobic.pkl"
SOLS_ANA  = "results/combined_solutions_anaerobic.pkl"
REM_AERO  = "Results/designs/aero_remeijer_summary.csv"
REM_ANA   = "Results/designs/ana_remeijer_summary.csv"
FIG_DIR   = "results/figures"

# ── condition colormaps ───────────────────────────────────────────────────────
CMAP_AERO = mcolors.LinearSegmentedColormap.from_list(
    "cmap_aero", VIRIDIS_QUANT, N=400)
CMAP_ANA  = mcolors.LinearSegmentedColormap.from_list(
    "cmap_ana", VIRIDIS_QUANT[::-1], N=400)

# ─────────────────────────────────────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────────────────────────────────────

EXCLUDE_SUBSYSTEMS = {
    "Transport [c, m]", "Transport [c, e]", "Transport [c, p]",
    "Transport[c, e]", "Transport [e, c]", "Exchange reaction",
    "Transport reactions", "Transport[c, m]",
}

def is_core_subsystem(s):
    if not s:
        return False
    if s in EXCLUDE_SUBSYSTEMS:
        return False
    if s.lower().startswith("transport"):
        return False
    if s.lower().startswith("exchange"):
        return False
    return True


def ko_frequency_df(designs_unique, rxn_subsystem, total):
    counts = Counter()
    for d in designs_unique:
        for rid, v in d.items():
            if v is not None and v < 0:
                counts[rid] += 1
    rows = []
    for ko, n in counts.items():
        sub = rxn_subsystem.get(ko, "Unknown")
        if is_core_subsystem(sub):
            rows.append({"ko": ko, "subsystem": sub,
                         "fraction": n / total})
    return (pd.DataFrame(rows)
            .sort_values("fraction", ascending=False)
            .reset_index(drop=True))


def ki_frequency_df(designs_unique, total):
    counts = Counter()
    for d in designs_unique:
        for rid, v in d.items():
            if v is not None and v > 0:
                counts[rid] += 1
    return {ki: n / total for ki, n in counts.items()}


def add_sugar_fractions(df):
    sugar_modules = {
        "glc__D":  {"eCAT": "eCAT_glc__D_e",
                    "pCAT": "pCAT_glc__D_e",
                    "ANA":  "ANA_glc__D_e"},
        "xyl__D":  {"eCAT": "eCAT_xyl__D_e",
                    "pCAT": "pCAT_xyl__D_e",
                    "ANA":  "ANA_xyl__D_e"},
        "arab__L": {"eCAT": "eCAT_arab__L_e",
                    "pCAT": "pCAT_arab__L_e",
                    "ANA":  "ANA_arab__L_e"},
    }
    for sugar, modules in sugar_modules.items():
        cols  = [c for c in modules.values() if c in df.columns]
        total = df[cols].fillna(0).abs().sum(axis=1)
        for module, col in modules.items():
            if col in df.columns:
                df[f"frac_{sugar}_{module}"] = (
                    df[col].fillna(0).abs() / (total + 1e-9))
    return df


def build_merged_remeijer(df_rem, df_lex):
    if df_rem is None:
        return None
    ok = df_rem[df_rem["status"] == "ok"].copy()
    merged = ok.merge(
        df_lex[df_lex["feasible"]][
            ["design_index", "balance_score_min",
             "n_kis", "n_kos", "kis", "kos"]
        ],
        on="design_index", how="left"
    )
    merged["n_interventions"] = merged["n_kis"] + merged["n_kos"]
    merged = add_sugar_fractions(merged)
    return merged


def style_ax(ax):
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
    ax.grid(True, axis="x", alpha=0.2, linewidth=0.5)


# ─────────────────────────────────────────────────────────────────────────────
# PLOT FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_distribution(df_lex, designs_unique, condition, cmap,
                      design_index=None, threshold=0.05):
    df_plot = (df_lex[df_lex["feasible"]].copy()
               .assign(n_interventions=lambda d: d["n_kis"] + d["n_kos"])
               .sort_values("balance_score_min", ascending=False)
               .reset_index(drop=True))

    norm       = mcolors.Normalize(
        vmin=0, vmax=df_plot["balance_score_min"].max())
    bar_colors = [cmap(norm(v)) for v in df_plot["balance_score_min"]]

    below         = df_plot.index[df_plot["balance_score_min"] < threshold]
    threshold_pos = (below[0] - 0.5) if len(below) > 0 else len(df_plot) - 0.5
    n_above       = int(threshold_pos + 0.5)
    n_below       = len(df_plot) - n_above

    fig, ax = plt.subplots(figsize=(10, 4), facecolor="white")

    ax.bar(df_plot.index, df_plot["n_interventions"],
           color=bar_colors, width=1.02, edgecolor=bar_colors,
           linewidth=0.3, zorder=2, rasterized=True)

    if design_index is not None:
        sel_rows = df_plot[df_plot["design_index"] == design_index]
        if not sel_rows.empty:
            sel_pos = sel_rows.index[0]
            ax.bar(sel_pos, df_plot.loc[sel_pos, "n_interventions"],
                   color="none", edgecolor="black",
                   linewidth=1.5, width=0.8, zorder=3)
            ax.annotate(
                "Selected design",
                xy=(sel_pos, df_plot.loc[sel_pos, "n_interventions"]),
                xytext=(sel_pos + 3,
                        df_plot.loc[sel_pos, "n_interventions"] + 2),
                fontsize=8,
                arrowprops=dict(arrowstyle="-", color="black", lw=0.8))

    ymax = ax.get_ylim()[1]
    ax.axvline(threshold_pos, color="black",
               linestyle="--", linewidth=1, zorder=4)
    ax.text(threshold_pos + 5, ymax * 0.92,
            f"{threshold*100:.0f}% threshold",
            rotation=90, va="top", ha="left", fontsize=8)
    ax.text((threshold_pos - 4) / 2, ymax * 0.98,
            f"n = {n_above}", ha="center", va="top", fontsize=7)
    ax.text(threshold_pos + (len(df_plot) - threshold_pos) / 2,
            ymax * 0.98,
            f"n = {n_below}", ha="left", va="top", fontsize=7)
    ax.text(0.8, 0.97, condition.capitalize(),
            transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="top", ha="left")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = plt.colorbar(sm, ax=ax, pad=0.02)
    cb.set_label("Co-consumption balance score", fontsize=9)
    cb.ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{x*100:.1f}%"))

    ax.set_xlabel(
        "Candidate designs ranked by co-consumption balance score",
        fontsize=11)
    ax.set_ylabel("Total interventions\n(KIs + KOs)", fontsize=11)
    ax.set_xticks([])
    ax.grid(True, alpha=0.2, linewidth=0.5, axis="y")
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"distribution_{condition}.png")
    plt.savefig(out, bbox_inches="tight", dpi=300)
    plt.show()
    print(f"  Saved: {out}")


def plot_ko_frequency(designs_unique, rxn_subsystem, condition, top_n=20):
    df_ko = ko_frequency_df(designs_unique, rxn_subsystem, len(designs_unique))
    top   = df_ko.head(top_n)

    unique_subs   = list(dict.fromkeys(top["subsystem"]))
    sub_color_map = {s: PASTEL_PALETTE[i % len(PASTEL_PALETTE)]
                     for i, s in enumerate(unique_subs)}
    bar_colors    = [sub_color_map[s] for s in top["subsystem"]]

    fig, ax = plt.subplots(figsize=(8, 7), facecolor="white")

    ax.barh(range(len(top)), top["fraction"],
            color=bar_colors, alpha=0.95,
            edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(
        [f"{row['ko']} — {row['subsystem'][:30]}"
         for _, row in top.iterrows()],
        fontsize=8)
    ax.set_xlabel("Fraction of designs with KO", fontsize=10)
    ax.set_title(condition.capitalize(), fontsize=12, fontweight="bold")
    ax.set_xlim(0, 1.05)

    handles = [plt.Rectangle((0, 0), 1, 1,
                color=sub_color_map[s], alpha=0.95, label=s)
               for s in unique_subs]
    ax.legend(handles=handles, fontsize=7, loc="lower right",
              framealpha=0.9, edgecolor="lightgray")
    style_ax(ax)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"ko_frequency_{condition}.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out}")


def plot_ki_usage(designs_aero, designs_ana):
    aero_ki = ki_frequency_df(designs_aero, len(designs_aero))
    ana_ki  = ki_frequency_df(designs_ana,  len(designs_ana))

    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor="white")
    x = np.arange(len(KI_ORDER))
    w = 0.35

    for i, ki in enumerate(KI_ORDER):
        grp   = KI_GROUPS[ki]
        color = KI_GROUP_COLORS[grp]
        ax.bar(i - w/2, aero_ki.get(ki, 0), w,
               color=color, alpha=0.95,
               edgecolor="white", linewidth=0.5)
        ax.bar(i + w/2, ana_ki.get(ki, 0), w,
               facecolor="none", edgecolor=color, linewidth=2.0)

    ax.set_xticks(x)
    ax.set_xticklabels(KI_ORDER, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Fraction of designs using KI", fontsize=10)
    ax.set_ylim(0, 1.18)
    ax.set_title("Heterologous KI pathway usage",
                 fontsize=12, fontweight="bold")
    ax.set_facecolor("white")
    ax.grid(True, axis="y", alpha=0.2, linewidth=0.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

    for pos in [2.5, 4.5, 6.5]:
        ax.axvline(pos, color="gray", linewidth=0.5,
                   linestyle="--", alpha=0.5)
    for xpos, label in [(1, "Shared oxidative"), (3.5, "Weimberg"),
                        (5.5, "Dahms"), (8, "Arabinose bacterial")]:
        ax.text(xpos, 1.11, label, ha="center", fontsize=8,
                color="gray", style="italic")

    group_handles = [mpatches.Patch(color=KI_GROUP_COLORS[g],
                                    alpha=0.95, label=g)
                     for g in KI_GROUP_COLORS]
    cond_handles  = [
        mpatches.Patch(facecolor="gray", alpha=0.95, label="Aerobic"),
        mpatches.Patch(facecolor="none", edgecolor="gray",
                       linewidth=2, label="Anaerobic"),
    ]
    ax.legend(handles=group_handles + cond_handles,
              fontsize=8, loc="lower center",
              bbox_to_anchor=(0.5, -0.45), ncol=6,
              framealpha=0.9, edgecolor="lightgray")

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "ki_usage.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out}")


def plot_sugar_dominant_module(df_aero, df_ana):
    if df_aero is None and df_ana is None:
        print("  No Remeijer data available, skipping.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), facecolor="white")

    for ax, (df, condition) in zip(axes, [
        (df_aero, "Aerobic"),
        (df_ana,  "Anaerobic"),
    ]):
        if df is None:
            ax.text(0.5, 0.5, "No Remeijer data",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(condition, fontsize=12, fontweight="bold")
            continue

        x     = np.arange(len(SUGARS))
        total = len(df)
        fracs = {}

        for sugar, _ in SUGARS:
            dest = df.apply(
                lambda row: max("eCAT", "pCAT", "ANA",
                                key=lambda m: row.get(
                                    f"frac_{sugar}_{m}", 0)),
                axis=1).value_counts()
            fracs[sugar] = {mod: dest.get(mod, 0) / total
                            for mod in MODULES}

        bottoms = np.zeros(len(SUGARS))
        for mod in MODULES:
            vals = [fracs[s][mod] for s, _ in SUGARS]
            ax.bar(x, vals, bottom=bottoms,
                   color=COLORS_MOD[mod], label=mod,
                   alpha=0.9, edgecolor="white", linewidth=0.8)
            for i, (v, b) in enumerate(zip(vals, bottoms)):
                if v > 0.10:
                    ax.text(i, b + v / 2, f"{v*100:.0f}%",
                            ha="center", va="center",
                            fontsize=9, color="white", fontweight="bold")
            bottoms += np.array(vals)

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in SUGARS], fontsize=10)
        ax.set_ylabel("Fraction of designs", fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{condition} (n={total})",
                     fontsize=10, fontweight="bold")
        ax.set_facecolor("white")
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)

    handles = [mpatches.Patch(color=COLORS_MOD[m], alpha=0.9, label=m)
               for m in MODULES]
    fig.legend(handles=handles, fontsize=9,
               loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.08),
               framealpha=0.9, edgecolor="lightgray")

    plt.suptitle(
        "Dominant metabolic module per sugar across candidate designs",
        fontsize=13)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "sugar_dominant_module.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    # ── load data ─────────────────────────────────────────────────────────────
    print("Loading data...")
    df_lex_aero = pd.read_csv(LEX_AERO)
    df_lex_ana  = pd.read_csv(LEX_ANA)

    with open(SOLS_AERO, "rb") as f:
        sols_aero = pickle.load(f)
    with open(SOLS_ANA, "rb") as f:
        sols_ana = pickle.load(f)

    designs_unique_aero = sols_aero.get_reaction_sd()
    designs_unique_ana  = sols_ana.get_reaction_sd()

    rxn_sub_aero = {r.id: (getattr(r, "subsystem", "") or "Unknown")
                    for r in model.reactions}
    rxn_sub_ana  = {r.id: (getattr(r, "subsystem", "") or "Unknown")
                    for r in model_anaerobic.reactions}

    df_rem_aero = pd.read_csv(REM_AERO) if os.path.exists(REM_AERO) else None
    df_rem_ana  = pd.read_csv(REM_ANA)  if os.path.exists(REM_ANA)  else None

    df_merged_aero = build_merged_remeijer(df_rem_aero, df_lex_aero)
    df_merged_ana  = build_merged_remeijer(df_rem_ana,  df_lex_ana)

    print(f"  Aerobic:   {len(df_lex_aero)} designs")
    print(f"  Anaerobic: {len(df_lex_ana)} designs")
    if df_merged_aero is not None:
        print(f"  Aerobic Remeijer:   {len(df_merged_aero)} designs")
    if df_merged_ana is not None:
        print(f"  Anaerobic Remeijer: {len(df_merged_ana)} designs")

    # ── plots ──────────────────────────────────────────────────────────────────
    print("\nPlot 1: Distribution...")
    for df_lex, designs_unique, condition, cmap in [
        (df_lex_aero, designs_unique_aero, "aerobic",   CMAP_AERO),
        (df_lex_ana,  designs_unique_ana,  "anaerobic", CMAP_ANA),
    ]:
        plot_distribution(df_lex, designs_unique, condition, cmap,
                          design_index=DESIGN_INDEX,
                          threshold=SCORE_THRESHOLD)

    print("\nPlot 2: KO frequency...")
    for designs_unique, rxn_sub, condition in [
        (designs_unique_aero, rxn_sub_aero, "aerobic"),
        (designs_unique_ana,  rxn_sub_ana,  "anaerobic"),
    ]:
        plot_ko_frequency(designs_unique, rxn_sub, condition)

    print("\nPlot 3: KI usage...")
    plot_ki_usage(designs_unique_aero, designs_unique_ana)

    print("\nPlot 4: Sugar dominant module...")
    plot_sugar_dominant_module(df_merged_aero, df_merged_ana)

    print(f"\nAll figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()