# ─────────────────────────────────────────────────────────────────────────────
# run_pipeline_2sugar.py
# Downstream pipeline for the TWO-SUGAR (glucose + xylose) designs.
#
# Why this exists instead of run_pipeline.py: the three-sugar pipeline
# hardcodes a 3-input AND gate. Its pass criterion
#   (and_gate.py:131)  grows_ABC and not grows_AB and ...
# inverts for two sugars, where AB *is* the target scenario. The SCENARIOS
# dict, config.SUGARS, lex_minimization.EX_COLS and plots.py's per-sugar
# dicts all assume three sugars as well.
#
# Reused unchanged (sugar-agnostic):
#   and_gate.apply_kis_kos_inplace
#   lex_minimization.lex_min_uptake_all_permutations  (takes ex_cols)
#   plots.plot_distribution, plots.plot_ko_frequency
#   plots.ko_frequency_df / ki_frequency_df / style_ax
#
# Reimplemented here (three-sugar assumptions):
#   the 2-input AND gate and its pass criterion
#   KI usage plot (KI_ORDER/KI_GROUPS in config are the arabinose set)
#
# Inputs:  results_2sugar/validation_{aerobic,anaerobic}.pkl
# Outputs: results_2sugar/and_gate_{cond}.csv
#          results_2sugar/lex_{summary,details}_{cond}.csv
#          results_2sugar/figures/*.png
# ─────────────────────────────────────────────────────────────────────────────

import os
import pickle

import matplotlib
matplotlib.use("Agg")          # headless; plots.py calls plt.show()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

from cobra.io import read_sbml_model
from cobra import Reaction

# ── user settings ─────────────────────────────────────────────────────────────
OUT_DIR   = "results_xi_only"
FIG_DIR   = f"{OUT_DIR}/figures"
MODEL_PATH = "models/yeast9_anaerobic_biggids.xml"

SOLS = {"aerobic":   f"{OUT_DIR}/validation_aerobic.pkl",
        "anaerobic": f"{OUT_DIR}/validation_anaerobic.pkl"}

MU_FIXED        = 0.1
SCORE_THRESHOLD = 0.05
PROGRESS_EVERY  = 100
MAX_DESIGNS     = None     # set an int to subsample for a quick look

RUN_AND_GATE = True
RUN_LEX_MIN  = True
RUN_PLOTS    = True

# two-sugar system
EX_GLC, EX_XYL, EX_ARAB = "EX_glc__D_e", "EX_xyl__D_e", "EX_arab__L_e"
BIOMASS  = "GROWTH"
MU_EPS   = 1e-9
KI_LIST  = ["XYLI1"]
EX_COLS  = (EX_GLC, EX_XYL)

# 2-input AND gate: grow on both, on neither alone
SCENARIOS = {"A":  {EX_GLC},
             "B":  {EX_XYL},
             "AB": {EX_GLC, EX_XYL}}

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

_ANA_SPECIFIC = ["EX_ergst_e", "EX_lanost_e", "EX_hdcea_e", "EX_zymst_e",
                 "EX_44mzym_e", "EX_ergtetrol_e", "EX_ocdcea_e"]
_ALLOWED_EXPORTS = {
    "EX_etoh_e", "EX_glyc_e", "EX_ac_e", "EX_succ_e", "EX_for_e",
    "EX_lac__L_e", "EX_lac__D_e", "EX_co2_e", "EX_h_e", "EX_gcald_e",
    "EX_pyr_e", "EX_etglyc_e", "EX_glx_e"}


# ─────────────────────────────────────────────────────────────────────────────
# MODEL — must match co_consumption_sd_paper_validation.py exactly
# ─────────────────────────────────────────────────────────────────────────────

def _add(model, rid, stoich, ub=1000.0):
    r = Reaction(rid)
    model.add_reactions([r])
    r.lower_bound, r.upper_bound = 0.0, ub
    r.add_metabolites({model.metabolites.get_by_id(k): v
                       for k, v in stoich.items()})


def build_model(condition):
    m = read_sbml_model(MODEL_PATH)
    if condition == "aerobic":
        for rid in _ANA_SPECIFIC:
            m.reactions.get_by_id(rid).lower_bound = 0.0
        m.reactions.get_by_id("EX_o2_e").lower_bound = -1000.0
    else:
        m.reactions.get_by_id("EX_o2_e").lower_bound = 0.0
        for rid in _ANA_SPECIFIC:
            m.reactions.get_by_id(rid).lower_bound = -1000.0

    _add(m, "XYLI1", {"xyl__D_c": -1, "xylu__D_c": 1})

    for r in m.reactions:
        if r.id.startswith("EX_") and r.lower_bound >= 0:
            r.bounds = (0, 1000) if r.id in _ALLOWED_EXPORTS else (0, 0)

    m.reactions.get_by_id(EX_GLC).bounds  = (-1000, 0)
    m.reactions.get_by_id(EX_XYL).bounds  = (-1000, 0)
    m.reactions.get_by_id(EX_ARAB).bounds = (0, 0)
    m.reactions.ATPM.bounds       = (0, 1000)
    m.reactions.ATPM_copy2.bounds = (0, 1000)
    m.objective = BIOMASS
    return m


def load_designs(path, limit=None):
    with open(path, "rb") as f:
        sols = pickle.load(f)
    designs = sols.get_reaction_sd()
    seen, uniq = set(), []
    for d in designs:
        sig = (tuple(sorted(k for k, v in d.items() if v is not None and v < 0)),
               tuple(sorted(k for k, v in d.items() if v is not None and v > 0)))
        if sig in seen:
            continue
        seen.add(sig)
        uniq.append(d)
    print(f"  {len(designs)} designs -> {len(uniq)} unique")
    return uniq[:limit] if limit else uniq


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — two-input AND gate
# ─────────────────────────────────────────────────────────────────────────────

def run_and_gate_2sugar(base_model, designs, ki_list, ko_list,
                        progress_every=PROGRESS_EVERY):
    from and_gate import apply_kis_kos_inplace
    rows  = []
    total = len(designs)
    for didx, design in enumerate(designs):
        if didx % progress_every == 0 or didx == total - 1:
            print(f"    {didx+1}/{total}", end="\r")
        with base_model as m:
            try:
                m.solver.problem.Params.OutputFlag = 0
            except Exception:
                pass
            apply_kis_kos_inplace(m, design, ki_list=ki_list, ko_list=ko_list)
            m.objective           = BIOMASS
            m.objective.direction = "max"

            kis = sorted(r for r, v in design.items() if v is not None and v > 0)
            kos = sorted(r for r, v in design.items() if v is not None and v < 0)
            row = {"design_index": didx, "n_kis": len(kis), "n_kos": len(kos),
                   "n_interventions": len(kis) + len(kos),
                   "kis": ";".join(kis), "kos": ";".join(kos)}

            for name, enabled in SCENARIOS.items():
                with m:
                    m.reactions.get_by_id(EX_GLC).bounds = \
                        (-1000., 0.) if EX_GLC in enabled else (0., 0.)
                    m.reactions.get_by_id(EX_XYL).bounds = \
                        (-1000., 0.) if EX_XYL in enabled else (0., 0.)
                    sol = m.optimize()
                    mu  = (float(sol.objective_value)
                           if sol.objective_value is not None else float("nan"))
                    row[f"mu_{name}"]     = mu
                    row[f"grows_{name}"]  = (sol.status == "optimal"
                                             and mu > MU_EPS)
                    row[f"status_{name}"] = sol.status

            # two-input criterion: AB is the target, A and B must both fail
            row["passes_AND_gate"] = bool(
                row.get("grows_AB", False)
                and not row.get("grows_A", False)
                and not row.get("grows_B", False))
            rows.append(row)
    print()
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — KI usage plot for the two-sugar KI set
# ─────────────────────────────────────────────────────────────────────────────

KI_ORDER_2S  = ["XYLI1"]
KI_LABELS_2S = {"XYLI1": "XYLI1\n(xylose isomerase)",
                "GNDA":  "GNDA\n(NAD$^+$ 6PGDH)"}
KI_COLORS_2S = {"XYLI1": "#8380C6", "GNDA": "#DB91C9"}


def plot_ki_usage_2sugar(designs_aero, designs_ana, fig_dir):
    from plots import ki_frequency_df
    aero = ki_frequency_df(designs_aero, len(designs_aero))
    ana  = ki_frequency_df(designs_ana,  len(designs_ana))

    fig, ax = plt.subplots(figsize=(6, 4.2), facecolor="white")
    x, w = np.arange(len(KI_ORDER_2S)), 0.35
    for i, ki in enumerate(KI_ORDER_2S):
        c = KI_COLORS_2S[ki]
        ax.bar(i - w/2, aero.get(ki, 0), w, color=c, alpha=0.95,
               edgecolor="white", linewidth=0.5)
        ax.bar(i + w/2, ana.get(ki, 0), w, facecolor="none",
               edgecolor=c, linewidth=2.0)
        for off, val in ((-w/2, aero.get(ki, 0)), (w/2, ana.get(ki, 0))):
            ax.text(i + off, val + 0.015, f"{val*100:.1f}%",
                    ha="center", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels([KI_LABELS_2S[k] for k in KI_ORDER_2S], fontsize=9)
    ax.set_ylabel("Fraction of designs using KI", fontsize=10)
    ax.set_ylim(0, max([0.1] + [aero.get(k, 0) for k in KI_ORDER_2S]
                              + [ana.get(k, 0) for k in KI_ORDER_2S]) * 1.35)
    ax.set_title("Knock-in usage — glucose + xylose designs",
                 fontsize=11, fontweight="bold")
    ax.set_facecolor("white")
    ax.grid(True, axis="y", alpha=0.2, linewidth=0.5)
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    ax.legend(handles=[
        mpatches.Patch(facecolor="gray", alpha=0.95, label="Aerobic"),
        mpatches.Patch(facecolor="none", edgecolor="gray",
                       linewidth=2, label="Anaerobic")],
        fontsize=8, loc="upper right", framealpha=0.9,
        edgecolor="lightgray")
    plt.tight_layout()
    out = os.path.join(fig_dir, "ki_usage_2sugar.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("TWO-SUGAR PIPELINE (glucose + xylose)")
    print("=" * 60)

    models, designs = {}, {}
    for cond in ("aerobic", "anaerobic"):
        if not os.path.exists(SOLS[cond]):
            print(f"{cond}: {SOLS[cond]} missing, skipping condition.")
            continue
        print(f"\nBuilding {cond} model...")
        models[cond] = build_model(cond)
        sol = models[cond].optimize()
        print(f"  status={sol.status}, growth={sol.objective_value:.4f}")
        print(f"Loading {cond} designs...")
        designs[cond] = load_designs(SOLS[cond], MAX_DESIGNS)

    ko_list = {r.id for c in models for r in models[c].reactions}
    ko_list = sorted(ko_list)

    # ── step 1: AND gate ──────────────────────────────────────────────────────
    if RUN_AND_GATE:
        print("\n" + "=" * 60)
        print("STEP 1: TWO-INPUT AND GATE")
        print("=" * 60)
        for cond in designs:
            out = f"{OUT_DIR}/and_gate_{cond}.csv"
            if os.path.exists(out):
                print(f"  {cond}: {out} exists, skipping.")
                continue
            print(f"\n  {cond}...")
            df = run_and_gate_2sugar(models[cond], designs[cond],
                                     KI_LIST, ko_list)
            df.to_csv(out, index=False)
            n = int(df["passes_AND_gate"].sum())
            print(f"  {cond}: {n}/{len(df)} pass "
                  f"({100*n/len(df):.1f}%)  -> {out}")

    # ── step 2: lex minimization ──────────────────────────────────────────────
    if RUN_LEX_MIN:
        print("\n" + "=" * 60)
        print("STEP 2: LEXICOGRAPHIC MINIMIZATION (2 sugars)")
        print("=" * 60)
        from lex_minimization import lex_min_uptake_all_permutations
        for cond in designs:
            out_s = f"{OUT_DIR}/lex_summary_{cond}.csv"
            out_d = f"{OUT_DIR}/lex_details_{cond}.csv"
            if os.path.exists(out_s) and os.path.exists(out_d):
                print(f"  {cond}: results exist, skipping.")
                continue
            print(f"\n  {cond}...")
            df_s, df_d = lex_min_uptake_all_permutations(
                base_model     = models[cond],
                designs_unique = designs[cond],
                ki_list        = KI_LIST,
                ko_list        = ko_list,
                ex_cols        = EX_COLS,          # <- two sugars
                uptake_lbs     = (-1000., -1000.),
                mu_fixed       = MU_FIXED,
                progress_every = PROGRESS_EVERY,
            )
            df_s.to_csv(out_s, index=False)
            df_d.to_csv(out_d, index=False)
            print(f"  Saved: {out_s}\n  Saved: {out_d}")
            feas = df_s[df_s["feasible"]]
            if not feas.empty:
                print(f"\n  Top 5 ({cond}) by balance score:")
                print(feas.sort_values("balance_score_min", ascending=False)
                          .head(5)[["design_index", "n_kis", "n_kos",
                                    "balance_score_min"]]
                          .to_string(index=False))

    # ── step 3: plots ─────────────────────────────────────────────────────────
    if RUN_PLOTS:
        print("\n" + "=" * 60)
        print("STEP 3: PLOTS")
        print("=" * 60)
        import plots
        plots.FIG_DIR         = FIG_DIR
        plots.SCORE_THRESHOLD = SCORE_THRESHOLD
        plots.DESIGN_INDEX    = None       # no hand-picked design here

        CMAPS = {
            "aerobic":   mcolors.LinearSegmentedColormap.from_list(
                "a", plots.VIRIDIS_QUANT, N=400),
            "anaerobic": mcolors.LinearSegmentedColormap.from_list(
                "b", plots.VIRIDIS_QUANT[::-1], N=400),
        }

        for cond in designs:
            lex_csv = f"{OUT_DIR}/lex_summary_{cond}.csv"
            if not os.path.exists(lex_csv):
                print(f"  {cond}: no lex summary, skipping plots.")
                continue
            df_lex = pd.read_csv(lex_csv)

            print(f"\n  Plot 1: distribution — {cond}")
            plots.plot_distribution(df_lex, designs[cond], cond,
                                    CMAPS[cond], design_index=None,
                                    threshold=SCORE_THRESHOLD)

            print(f"  Plot 2: KO frequency — {cond}")
            rxn_sub = {r.id: (getattr(r, "subsystem", "") or "Unknown")
                       for r in models[cond].reactions}
            plots.plot_ko_frequency(designs[cond], rxn_sub, cond)

        if len(designs) == 2:
            print("\n  Plot 3: KI usage (both conditions)")
            plot_ki_usage_2sugar(designs["aerobic"], designs["anaerobic"],
                                 FIG_DIR)
        else:
            print("\n  Plot 3: needs both conditions, skipping.")

        # plots.plot_sugar_dominant_module is NOT run: it needs the
        # eCAT/pCAT/ANA module columns from the Remeijer summary files,
        # which only exist for the three-sugar runs.
        print("\n  (skipped sugar-dominant-module plot — needs Remeijer "
              "inputs, not generated for the two-sugar runs)")

    print("\n" + "=" * 60)
    print("TWO-SUGAR PIPELINE COMPLETE")
    print("=" * 60)
