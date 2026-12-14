# ─────────────────────────────────────────────────────────────────────────────
# 03_design_analysis.py
# Saves a selected design's model in unsplit and split XML formats,
# runs pFBA at growth=0.1, and saves normalized flux CSV.
#
# User settings at the top of the file — change DESIGN_INDEX and CONDITION
# to analyze a different design.
#
# Inputs:
#   results/combined_solutions_aerobic.pkl  (or anaerobic)
#   results/lex_summary_aerobic.csv         (or anaerobic)
#
# Outputs:
#   models/design_{DESIGN_INDEX}_unsplit_{CONDITION}.xml
#   models/design_{DESIGN_INDEX}_split_{CONDITION}.xml
#   results/design_{DESIGN_INDEX}_fluxes_{CONDITION}.csv
# ─────────────────────────────────────────────────────────────────────────────

import os
import pickle
import pandas as pd
from cobra.io import write_sbml_model
from cobra import Reaction
from cobra.flux_analysis import pfba

from model_setup import (
    model, model_anaerobic,
    ki_cost, ko_cost_in_reactions,
)
from and_gate import apply_kis_kos_inplace

# ── user settings ─────────────────────────────────────────────────────────────
DESIGN_INDEX = 454        # index in designs_unique
CONDITION    = "aerobic"  # "aerobic" or "anaerobic"
MU_FIXED     = 0.1
# ─────────────────────────────────────────────────────────────────────────────

# ── paths ─────────────────────────────────────────────────────────────────────
SOLS_PKL = f"results/combined_solutions_{CONDITION}.pkl"
LEX_CSV  = f"results/lex_summary_{CONDITION}.csv"
OUT_DIR  = "models"

out_unsplit = f"{OUT_DIR}/design_{DESIGN_INDEX}_unsplit_{CONDITION}.xml"
out_split   = f"{OUT_DIR}/design_{DESIGN_INDEX}_split_{CONDITION}.xml"
out_fluxes  = f"results/design_{DESIGN_INDEX}_fluxes_{CONDITION}.csv"

os.makedirs(OUT_DIR,   exist_ok=True)
os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def split_reversible_reactions(model, suffix_fwd="_fwd", suffix_rev="_rev"):
    """
    Split every reversible reaction (lb < 0) into two irreversible reactions.
    Irreversible reactions (lb >= 0) are kept as-is.
    Returns the modified model (in-place).
    """
    to_remove, to_add = [], []
    total = len(model.reactions)

    for i, rxn in enumerate(model.reactions):
        print(f"  Splitting reactions {i+1}/{total}", end="\r")
        lb = float(rxn.lower_bound)
        ub = float(rxn.upper_bound)

        if lb < 0:
            fwd = Reaction(rxn.id + suffix_fwd)
            fwd.name               = (rxn.name or rxn.id) + " (forward)"
            fwd.subsystem          = getattr(rxn, "subsystem", "")
            fwd.lower_bound        = 0.0
            fwd.upper_bound        = max(ub, 0.0)
            fwd.gene_reaction_rule = rxn.gene_reaction_rule or ""
            fwd.add_metabolites({m: c for m, c in rxn.metabolites.items()})

            rev = Reaction(rxn.id + suffix_rev)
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


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

# load solutions
print(f"Loading {CONDITION} solutions...")
with open(SOLS_PKL, "rb") as f:
    sols = pickle.load(f)
designs_unique = sols.get_reaction_sd()

design = designs_unique[DESIGN_INDEX]
kis    = sorted([rid for rid, v in design.items() if v is not None and v > 0])
kos    = sorted([rid for rid, v in design.items() if v is not None and v < 0])

print(f"\nDesign {DESIGN_INDEX} ({CONDITION}):")
print(f"  KIs ({len(kis)}): {kis}")
print(f"  KOs ({len(kos)}): {kos}")

# load balance score
if os.path.exists(LEX_CSV):
    df_lex = pd.read_csv(LEX_CSV)
    row    = df_lex[df_lex["design_index"] == DESIGN_INDEX]
    if not row.empty:
        print(f"  Balance score (min): "
              f"{row['balance_score_min'].values[0]:.4f}")

# select base model
base_model = model if CONDITION == "aerobic" else model_anaerobic

# ── 1. build design model ─────────────────────────────────────────────────────
model_design = base_model.copy()
apply_kis_kos_inplace(
    model_design, design,
    ki_list=list(ki_cost.keys()),
    ko_list=list(ko_cost_in_reactions.keys()),
    ki_bounds=(0.0, 1000.0),
    ki_off_bounds=(0.0, 0.0),
    ko_bounds=(0.0, 0.0),
)
model_design.reactions.GROWTH.bounds = (0, 1000)
model_design.objective               = "GROWTH"

sol_check = model_design.optimize()
print(f"\nPre-split sanity — status: {sol_check.status}, "
      f"growth: {sol_check.objective_value:.4f}")

# ── 2. save unsplit XML ───────────────────────────────────────────────────────
write_sbml_model(model_design, out_unsplit)
print(f"Saved unsplit: {out_unsplit}")

# ── 3. split and save split XML ───────────────────────────────────────────────
print("Splitting reversible reactions...")
model_split = model_design.copy()
model_split = split_reversible_reactions(model_split)

model_split.reactions.GROWTH.bounds = (MU_FIXED, MU_FIXED)
model_split.objective               = "GROWTH"
model_split.objective.direction     = "max"
sol_split = model_split.optimize()
print(f"Post-split sanity — status: {sol_split.status}, "
      f"growth: {sol_split.objective_value:.4f}")

write_sbml_model(model_split, out_split)
print(f"Saved split: {out_split}")

# ── 4. pFBA and save flux CSV ─────────────────────────────────────────────────
print("Running pFBA...")
# replace this block in run_pipeline.py (step 3) and design_analysis.py:

model_flux = model_design.copy()
model_flux.reactions.GROWTH.bounds = (MU_FIXED, MU_FIXED)
model_flux.objective               = "GROWTH"
sol_pfba = pfba(model_flux)

# fix: fluxes is a Series, index=reaction_id, values=flux
df_fluxes = (sol_pfba.fluxes
             .reset_index()
             .rename(columns={"index": "reaction_id",
                               "fluxes": "flux"}))

# add subsystem
rxn_ids = {r.id for r in model_flux.reactions}
df_fluxes["subsystem"] = df_fluxes["reaction_id"].map(
    lambda rid: getattr(model_flux.reactions.get_by_id(rid),
                        "subsystem", "")
    if rid in rxn_ids else ""
)
df_fluxes["flux_normalized"] = df_fluxes["flux"] / MU_FIXED

df_fluxes.to_csv(out_fluxes, index=False)
print(f"  Saved: {out_fluxes}")

# quick summary of active exchange fluxes
ex_fluxes = df_fluxes[
    df_fluxes["reaction_id"].str.startswith("EX_") &
    (df_fluxes["flux"].abs() > 1e-6)
].sort_values("flux")
print("\nActive exchange fluxes:")
print(ex_fluxes[["reaction_id", "flux"]].to_string(index=False))