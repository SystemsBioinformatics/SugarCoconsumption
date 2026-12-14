# ─────────────────────────────────────────────────────────────────────────────
# 01_and_gate.py
# Verifies that each unique design grows on all three sugars combined
# but not on any single sugar or pair alone (AND gate).
# Runs for both aerobic and anaerobic conditions.
#
# Inputs:
#   results/combined_solutions_aerobic.pkl
#   results/combined_solutions_anaerobic.pkl
#
# Outputs:
#   results/and_gate_aerobic.csv
#   results/and_gate_anaerobic.csv
# ─────────────────────────────────────────────────────────────────────────────

import os
import pickle
import numpy as np
import pandas as pd
from model_setup import (
    model, model_anaerobic,
    ki_cost, ko_cost_in_reactions,
)
from helpers import ko_signature

# ── paths ─────────────────────────────────────────────────────────────────────
SOLS_PKL_AERO = "results/combined_solutions_aerobic.pkl"
SOLS_PKL_ANA  = "results/combined_solutions_anaerobic.pkl"
OUT_AERO      = "results/and_gate_aerobic.csv"
OUT_ANA       = "results/and_gate_anaerobic.csv"

EX_GLC  = "EX_glc__D_e"
EX_XYL  = "EX_xyl__D_e"
EX_ARAB = "EX_arab__L_e"
BIOMASS = "GROWTH"
MU_EPS  = 1e-9

SCENARIOS = {
    "A":   {EX_GLC},
    "B":   {EX_XYL},
    "C":   {EX_ARAB},
    "AB":  {EX_GLC, EX_XYL},
    "AC":  {EX_GLC, EX_ARAB},
    "BC":  {EX_XYL, EX_ARAB},
    "ABC": {EX_GLC, EX_XYL, EX_ARAB},
}

# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def to_float_or_nan(x):
    return float(x) if x is not None else float("nan")


def apply_kis_kos_inplace(
    m, design, ki_list, ko_list,
    ki_bounds=(0.0, 1000.0), ki_off_bounds=(0.0, 0.0), ko_bounds=(0.0, 0.0),
):
    ki_set = set(ki_list)
    ko_set = set(ko_list)

    if isinstance(design, dict):
        selected_kos = {rid for rid, v in design.items() if v is not None and v < 0}
        selected_kis = {rid for rid, v in design.items() if v is not None and v > 0}
    else:
        selected     = set(design)
        selected_kos = selected
        selected_kis = selected

    for rid in ki_set:
        if rid in m.reactions:
            rxn = m.reactions.get_by_id(rid)
            rxn.bounds = ki_bounds if rid in selected_kis else ki_off_bounds

    for rid in selected_kos:
        if rid in ko_set and rid in m.reactions:
            m.reactions.get_by_id(rid).bounds = ko_bounds


def run_and_gate(base_model, designs_unique, label, progress_every=50):
    results = []
    total   = len(designs_unique)

    for didx, design in enumerate(designs_unique):
        if didx % progress_every == 0 or didx == total - 1:
            print(f"  {didx+1}/{total}", end="\r")

        with base_model as m:
            try:
                m.solver.problem.Params.OutputFlag = 0
            except Exception:
                pass

            apply_kis_kos_inplace(
                m, design,
                ki_list=list(ki_cost.keys()),
                ko_list=list(ko_cost_in_reactions.keys()),
            )
            m.objective           = BIOMASS
            m.objective.direction = "max"

            kis = sorted([rid for rid, v in design.items() if v is not None and v > 0])
            kos = sorted([rid for rid, v in design.items() if v is not None and v < 0])
            row = {
                "design_index":   didx,
                "n_kos":          len(kos),
                "n_kis":          len(kis),
                "n_interventions": len(kos) + len(kis),
                "kos":            ";".join(kos),
                "kis":            ";".join(kis),
            }

            for name, enabled in SCENARIOS.items():
                with m:
                    m.reactions.get_by_id(EX_GLC).bounds  = \
                        (-1000., 0.) if EX_GLC  in enabled else (0., 0.)
                    m.reactions.get_by_id(EX_XYL).bounds  = \
                        (-1000., 0.) if EX_XYL  in enabled else (0., 0.)
                    m.reactions.get_by_id(EX_ARAB).bounds = \
                        (-1000., 0.) if EX_ARAB in enabled else (0., 0.)

                    sol   = m.optimize()
                    mu    = to_float_or_nan(sol.objective_value)
                    grows = (sol.status == "optimal") and (mu > MU_EPS)

                    row[f"mu_{name}"]     = mu
                    row[f"grows_{name}"]  = grows
                    row[f"status_{name}"] = getattr(sol, "status", None)

            row["passes_AND_gate"] = (
                row.get("grows_ABC", False)
                and not row.get("grows_A",  False)
                and not row.get("grows_B",  False)
                and not row.get("grows_C",  False)
                and not row.get("grows_AB", False)
                and not row.get("grows_AC", False)
                and not row.get("grows_BC", False)
            )
            results.append(row)

    print()
    df  = pd.DataFrame(results)
    n   = df["passes_AND_gate"].sum()
    print(f"  AND gate: {n}/{len(df)} designs pass ({100*n/len(df):.1f}%)")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs("results", exist_ok=True)

for base_model, sols_pkl, out_path, label in [
    (model,           SOLS_PKL_AERO, OUT_AERO, "Aerobic"),
    (model_anaerobic, SOLS_PKL_ANA,  OUT_ANA,  "Anaerobic"),
]:
    if os.path.exists(out_path):
        print(f"{label}: {out_path} already exists, skipping.")
        continue

    print(f"\nRunning AND gate — {label}...")
    with open(sols_pkl, "rb") as f:
        sols = pickle.load(f)
    designs_unique = sols.get_reaction_sd()

    df = run_and_gate(base_model, designs_unique, label)
    df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}")

print("\nDone.")