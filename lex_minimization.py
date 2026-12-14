# ─────────────────────────────────────────────────────────────────────────────
# 02_lex_minimization.py
# Lexicographic minimization of sugar uptakes for all unique designs.
# Runs all 6 permutations per design and reports worst-case balance score.
# Runs for both aerobic and anaerobic conditions.
#
# Inputs:
#   results/combined_solutions_aerobic.pkl
#   results/combined_solutions_anaerobic.pkl
#
# Outputs:
#   results/lex_summary_aerobic.csv
#   results/lex_details_aerobic.csv
#   results/lex_summary_anaerobic.csv
#   results/lex_details_anaerobic.csv
# ─────────────────────────────────────────────────────────────────────────────

import os
import pickle
import itertools
import numpy as np
import pandas as pd
from model_setup import (
    model, model_anaerobic,
    ki_cost, ko_cost_in_reactions,
)
from and_gate import apply_kis_kos_inplace

# ── paths ─────────────────────────────────────────────────────────────────────
SOLS_PKL_AERO    = "results/combined_solutions_aerobic.pkl"
SOLS_PKL_ANA     = "results/combined_solutions_anaerobic.pkl"
OUT_SUMMARY_AERO = "results/lex_summary_aerobic.csv"
OUT_DETAILS_AERO = "results/lex_details_aerobic.csv"
OUT_SUMMARY_ANA  = "results/lex_summary_anaerobic.csv"
OUT_DETAILS_ANA  = "results/lex_details_anaerobic.csv"

EX_COLS    = ("EX_glc__D_e", "EX_xyl__D_e", "EX_arab__L_e")
UPTAKE_LBS = (-1000., -1000., -1000.)
BIOMASS    = "GROWTH"
MU_FIXED   = 0.1
EPS        = 1e-9

# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def _minimize_sugar_sequential(m, ordered_ex, biomass_id, mu_fixed, eps=1e-9):
    """
    Lexicographically minimize sugar uptakes in the given order.
    Fixes each sugar at its minimum before moving to the next.
    Returns dict {ex_id: min_uptake} or None if infeasible.
    """
    fixed = {}
    for ex_id in ordered_ex:
        for fid, fval in fixed.items():
            m.reactions.get_by_id(fid).bounds = (fval, fval)
        rxn = m.reactions.get_by_id(ex_id)
        m.objective           = rxn
        m.objective.direction = "max"
        sol = m.optimize()
        if sol is None or sol.status != "optimal":
            return None
        v = float(sol.fluxes[ex_id])
        if v > -eps:
            v = 0.0
        fixed[ex_id] = v
    return {ex_id: -v for ex_id, v in fixed.items()}


def lex_min_uptake_all_permutations(
    base_model, designs_unique,
    ki_list, ko_list,
    biomass_id=BIOMASS,
    ex_cols=EX_COLS,
    uptake_lbs=UPTAKE_LBS,
    mu_fixed=MU_FIXED,
    progress_every=50,
    eps=EPS,
):
    """
    For each design run all 6 permutations of lexicographic sugar minimization.
    Balance score = min(sugar_uptake / total_uptake) across all permutations
    (worst case).

    """
    ex_cols     = list(ex_cols)
    sugar_names = [e.replace("EX_", "").replace("_e", "") for e in ex_cols]
    all_perms   = list(itertools.permutations(range(len(ex_cols))))

    summary_rows, detail_rows = [], []
    total = len(designs_unique)

    for didx, design in enumerate(designs_unique):
        if didx % progress_every == 0 or didx == total - 1:
            print(f"  {didx+1}/{total}", end="\r")

        with base_model as m:
            try:
                m.solver.problem.Params.OutputFlag = 0
            except Exception:
                pass

            apply_kis_kos_inplace(
                m, design=design,
                ki_list=ki_list, ko_list=ko_list,
                ki_bounds=(0.0, 1000.0),
                ki_off_bounds=(0.0, 0.0),
                ko_bounds=(0.0, 0.0),
            )

            m.reactions.get_by_id(biomass_id).bounds = (mu_fixed, mu_fixed)
            for ex, lb in zip(ex_cols, uptake_lbs):
                m.reactions.get_by_id(ex).bounds = (lb, 0.0)

            m.objective           = biomass_id
            m.objective.direction = "max"
            preflight             = m.optimize()
            feasible              = (
                preflight is not None
                and preflight.status == "optimal"
                and float(preflight.objective_value) >= mu_fixed - eps
            )

            kis = sorted([rid for rid, v in design.items() if v is not None and v > 0])
            kos = sorted([rid for rid, v in design.items() if v is not None and v < 0])
            base_info = {
                "design_index": didx,
                "kis":          ";".join(kis),
                "kos":          ";".join(kos),
                "n_kis":        len(kis),
                "n_kos":        len(kos),
                "feasible":     feasible,
            }

            if not feasible:
                for perm in all_perms:
                    detail_rows.append({
                        **base_info,
                        "perm": "→".join(sugar_names[i] for i in perm),
                        **{f"min_upt_{sugar_names[i]}": np.nan
                           for i in range(len(ex_cols))},
                        "min_of_mins":  np.nan,
                        "balance_score": np.nan,
                    })
                summary_rows.append({
                    **base_info,
                    **{f"min_upt_{nm}_{s}": np.nan
                       for nm in sugar_names
                       for s in ["mean", "min", "max", "std"]},
                    "bottleneck_mean":    np.nan,
                    "bottleneck_min":     np.nan,
                    "bottleneck_max":     np.nan,
                    "balance_score_mean": np.nan,
                    "balance_score_min":  np.nan,
                    "balance_score_max":  np.nan,
                })
                continue

            perm_results = []
            for perm in all_perms:
                ordered_ex = [ex_cols[i] for i in perm]
                perm_label = "→".join(sugar_names[i] for i in perm)

                with m as m2:
                    result = _minimize_sugar_sequential(
                        m2, ordered_ex, biomass_id, mu_fixed, eps=eps)

                if result is None:
                    uptakes     = {sugar_names[i]: np.nan
                                   for i in range(len(ex_cols))}
                    min_of_mins = np.nan
                    balance     = np.nan
                else:
                    uptakes     = {sugar_names[i]: result[ex_cols[i]]
                                   for i in range(len(ex_cols))}
                    vals        = np.array(list(uptakes.values()), dtype=float)
                    min_of_mins = float(np.nanmin(vals))
                    total_upt   = float(np.nansum(vals))
                    balance     = (float(np.nanmin(vals) / total_upt)
                                   if total_upt > eps else np.nan)

                detail_rows.append({
                    **base_info,
                    "perm": perm_label,
                    **{f"min_upt_{nm}": uptakes[nm] for nm in sugar_names},
                    "min_of_mins":   min_of_mins,
                    "balance_score": balance,
                })
                perm_results.append(uptakes)

            perm_df        = pd.DataFrame(perm_results)
            bottlenecks    = perm_df.min(axis=1)
            balance_scores = perm_df.min(axis=1) / (perm_df.sum(axis=1) + eps)
            summary        = {**base_info}

            for nm in sugar_names:
                col = perm_df[nm]
                summary[f"min_upt_{nm}_mean"] = float(col.mean())
                summary[f"min_upt_{nm}_min"]  = float(col.min())
                summary[f"min_upt_{nm}_max"]  = float(col.max())
                summary[f"min_upt_{nm}_std"]  = float(col.std())

            summary["bottleneck_mean"]    = float(bottlenecks.mean())
            summary["bottleneck_min"]     = float(bottlenecks.min())
            summary["bottleneck_max"]     = float(bottlenecks.max())
            summary["balance_score_mean"] = float(balance_scores.mean())
            summary["balance_score_min"]  = float(balance_scores.min())
            summary["balance_score_max"]  = float(balance_scores.max())
            summary_rows.append(summary)

    print()
    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs("results", exist_ok=True)

for base_model, sols_pkl, out_summary, out_details, label in [
    (model,           SOLS_PKL_AERO, OUT_SUMMARY_AERO,
     OUT_DETAILS_AERO, "Aerobic"),
    (model_anaerobic, SOLS_PKL_ANA,  OUT_SUMMARY_ANA,
     OUT_DETAILS_ANA,  "Anaerobic"),
]:
    if os.path.exists(out_summary) and os.path.exists(out_details):
        print(f"{label}: results already exist, skipping.")
        continue

    print(f"\nRunning lex minimization — {label}...")
    with open(sols_pkl, "rb") as f:
        sols = pickle.load(f)
    designs_unique = sols.get_reaction_sd()

    df_summary, df_details = lex_min_uptake_all_permutations(
        base_model     = base_model,
        designs_unique = designs_unique,
        ki_list        = list(ki_cost.keys()),
        ko_list        = list(ko_cost_in_reactions.keys()),
        progress_every = 50,
    )

    df_summary.to_csv(out_summary, index=False)
    df_details.to_csv(out_details, index=False)
    print(f"  Saved: {out_summary}")
    print(f"  Saved: {out_details}")

    ranked = (df_summary[df_summary["feasible"]]
              .sort_values("balance_score_min", ascending=False)
              .reset_index(drop=True))
    print(f"\n  Top 5 designs by balance_score_min:")
    print(ranked[["design_index", "n_kis", "n_kos",
                  "balance_score_min"]].head(5).to_string(index=False))

print("\nDone.")