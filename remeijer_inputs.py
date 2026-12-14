# ─────────────────────────────────────────────────────────────────────────────
# 05_remeijer_inputs.py
# Generates input files for the Remeijer DisentangleMetabolism tool.
# Produces:
#   - Two pre-split base XML models (aerobic + anaerobic), generated once
#   - One xlsx per design with flux constraints
#
# Skips per-design xlsx files that already exist.
#
# Inputs:
#   results/combined_solutions_aerobic.pkl
#   results/combined_solutions_anaerobic.pkl
#
# Outputs:
#   models/yeast9_biggids_split_aero_base.xml
#   models/yeast9_biggids_split_ana_base.xml
#   input_files/designs/readfile_{aero|ana}_design_{i}.xlsx
# ─────────────────────────────────────────────────────────────────────────────

import os
import pickle
import numpy as np
import pandas as pd
from cobra.io import write_sbml_model
from cobra import Reaction

from model_setup import (
    model, model_anaerobic,
    ki_cost, ko_cost_in_reactions,
)

# ── paths ─────────────────────────────────────────────────────────────────────
SOLS_PKL_AERO    = "results/combined_solutions_aerobic.pkl"
SOLS_PKL_ANA     = "results/combined_solutions_anaerobic.pkl"
SPLIT_MODEL_AERO = "models/yeast9_biggids_split_aero_base.xml"
SPLIT_MODEL_ANA  = "models/yeast9_biggids_split_ana_base.xml"
INPUT_DIR        = "input_files/designs"

BIOMASS  = "GROWTH"
MU_FIXED = 0.1

os.makedirs("models",    exist_ok=True)
os.makedirs(INPUT_DIR,   exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def split_reversible_reactions(model):
    """
    Split every reversible reaction (lb < 0) into two irreversible reactions.
    Returns the modified model (in-place).
    """
    to_remove, to_add = [], []
    total = len(model.reactions)

    for i, rxn in enumerate(model.reactions):
        print(f"  Splitting {i+1}/{total}", end="\r")
        lb = float(rxn.lower_bound)
        ub = float(rxn.upper_bound)

        if lb < 0:
            fwd = Reaction(rxn.id + "_fwd")
            fwd.name               = (rxn.name or rxn.id) + " (forward)"
            fwd.subsystem          = getattr(rxn, "subsystem", "")
            fwd.lower_bound        = 0.0
            fwd.upper_bound        = max(ub, 0.0)
            fwd.gene_reaction_rule = rxn.gene_reaction_rule or ""
            fwd.add_metabolites({m: c for m, c in rxn.metabolites.items()})

            rev = Reaction(rxn.id + "_rev")
            rev.name               = (rxn.name or rxn.id) + " (reverse)"
            rev.subsystem          = getattr(rxn, "subsystem", "")
            rev.lower_bound        = 0.0
            rev.upper_bound        = -lb
            rev.gene_reaction_rule = rxn.gene_reaction_rule or ""
            rev.add_metabolites({m: -c for m, c in rxn.metabolites.items()})

            to_add   += [fwd, rev]
            to_remove.append(rxn)

    model.remove_reactions(to_remove, remove_orphans=False)
    model.add_reactions(to_add)
    print()
    print(f"  Split {len(to_remove)} reversible reactions "
          f"into {len(to_add)} irreversible halves.")
    print(f"  Total reactions after split: {len(model.reactions)}")
    return model


def build_constraints(design, split_model, ki_list, ko_list, mu_fixed=MU_FIXED):
    """
    Build a DataFrame of flux constraints for a given design,
    formatted for the Remeijer xlsx input format.
    """
    ki_set = set(ki_list)
    ko_set = set(ko_list)

    selected_kis = {rid for rid, v in design.items() if v is not None and v > 0}
    selected_kos = {rid for rid, v in design.items() if v is not None and v < 0}

    split_rxn_ids = {r.id for r in split_model.reactions}
    rows = []

    # KI constraints
    for rid in ki_set:
        if rid in split_rxn_ids:
            ub = 1000.0 if rid in selected_kis else 0.0
            rows.append({"reaction": rid, "lb": 0.0, "ub": ub})

    # KO constraints — zero both fwd and rev if present
    for rid in selected_kos:
        if rid not in ko_set:
            continue
        if rid + "_fwd" in split_rxn_ids:
            rows.append({"reaction": rid + "_fwd", "lb": 0.0, "ub": 0.0})
            rows.append({"reaction": rid + "_rev", "lb": 0.0, "ub": 0.0})
        elif rid in split_rxn_ids:
            rows.append({"reaction": rid, "lb": 0.0, "ub": 0.0})

    # fix growth
    rows.append({"reaction": BIOMASS, "lb": mu_fixed, "ub": mu_fixed})

    return pd.DataFrame(rows)


def write_remeijer_xlsx(design_idx, design, split_model,
                        ki_list, ko_list, label, out_dir):
    """Write one Remeijer input xlsx for a single design."""
    out_path = os.path.join(out_dir, f"readfile_{label}_design_{design_idx}.xlsx")

    if os.path.exists(out_path):
        return False  # skipped

    df_constraints = build_constraints(
        design, split_model, ki_list, ko_list)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        # sheet 1: model info
        pd.DataFrame([{
            "parameter":              "model",
            "value":                  f"yeast9_biggids_split_{label}_base.xml",
            "reversible reactions present": "FALSE",
        }]).to_excel(writer, sheet_name="info", index=False)

        # sheet 2: constraints
        df_constraints.to_excel(
            writer, sheet_name="constraints", index=False)

    return True  # written


# ─────────────────────────────────────────────────────────────────────────────
# 1. GENERATE SPLIT BASE MODELS (once)
# ─────────────────────────────────────────────────────────────────────────────

for base_model, split_path, label in [
    (model,           SPLIT_MODEL_AERO, "aero"),
    (model_anaerobic, SPLIT_MODEL_ANA,  "ana"),
]:
    if os.path.exists(split_path):
        print(f"Split model already exists: {split_path}")
        continue

    print(f"\nGenerating split base model — {label}...")

    # sanity check before splitting
    sol = base_model.optimize()
    print(f"  Pre-split: status={sol.status}, "
          f"growth={sol.objective_value:.4f}")

    split = base_model.copy()
    split = split_reversible_reactions(split)
    write_sbml_model(split, split_path)
    print(f"  Saved: {split_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. LOAD SPLIT MODELS
# ─────────────────────────────────────────────────────────────────────────────

from cobra.io import read_sbml_model

print("\nLoading split models...")
split_model_aero = read_sbml_model(SPLIT_MODEL_AERO)
split_model_ana  = read_sbml_model(SPLIT_MODEL_ANA)
print(f"  Aerobic split:   {len(split_model_aero.reactions)} reactions")
print(f"  Anaerobic split: {len(split_model_ana.reactions)} reactions")

# ─────────────────────────────────────────────────────────────────────────────
# 3. GENERATE PER-DESIGN XLSX FILES
# ─────────────────────────────────────────────────────────────────────────────

for sols_pkl, split_model, label in [
    (SOLS_PKL_AERO, split_model_aero, "aero"),
    (SOLS_PKL_ANA,  split_model_ana,  "ana"),
]:
    print(f"\nGenerating Remeijer input files — {label}...")

    with open(sols_pkl, "rb") as f:
        sols = pickle.load(f)
    designs_unique = sols.get_reaction_sd()

    n_written  = 0
    n_skipped  = 0

    for design_idx, design in enumerate(designs_unique):
        written = write_remeijer_xlsx(
            design_idx  = design_idx,
            design      = design,
            split_model = split_model,
            ki_list     = list(ki_cost.keys()),
            ko_list     = list(ko_cost_in_reactions.keys()),
            label       = label,
            out_dir     = INPUT_DIR,
        )
        if written:
            n_written += 1
        else:
            n_skipped += 1

        if (design_idx + 1) % 50 == 0 or design_idx == len(designs_unique) - 1:
            print(f"  {design_idx+1}/{len(designs_unique)} "
                  f"(written: {n_written}, skipped: {n_skipped})", end="\r")

    print()
    print(f"  Done — written: {n_written}, skipped: {n_skipped}")

print("\nDone.")