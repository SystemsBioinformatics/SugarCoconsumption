# ─────────────────────────────────────────────────────────────────────────────
# co_consumption_sd_xi_only.py
#
# Validation run, XI-only variant.
#
# Tests whether the SD pipeline recovers the rationally-engineered core of
# Papapetridis et al. 2018 (FEMS Yeast Res 18:foy056) for forced
# glucose-xylose co-consumption: a heterologous xylose isomerase knock-in
# together with the pgi1D / rpe1D knockouts.
#
# Difference from co_consumption_sd_paper_validation.py: GNDA is removed
# entirely. In the paper GndA is not an added pathway but a *replacement*
# of the native Gnd1/Gnd2 — an NADPH -> NADH cofactor swap serving redox
# balance during fermentation — so it is not a co-consumption intervention
# and does not belong in the candidate set. Leaving the reaction in the
# model without costing it would also make it freely usable, which would
# distort the search.
#
# KI candidate set is therefore exactly one reaction:
#   XYLI1 - xylose isomerase   (xyl__D_c -> xylu__D_c)
#
# KOs stay unrestricted (gene_kos=True, all 1162 model genes), so PGI1,
# RPE1, GRE3, GND1, GND2 and HXK2 are all reachable by the solver.
#
# Not representable, hence absent: XKS1 / ZWF1 / SOL3 / TKL1 / TAL1 /
# NQM1 / RKI1 / TKL2 overexpression (capacity changes, not knock-ins) and
# GAL83-G673T (gene not in yeast9).
#
# The model is NOT modified beyond adding XYLI1 — no bypass blocking, no
# bound tuning. Search settings match co_consumption_sd_paper_validation.py
# so the two runs stay comparable.
#
# Outputs:
#   results_xi_only/validation_aerobic.pkl
#   results_xi_only/validation_anaerobic.pkl
# ─────────────────────────────────────────────────────────────────────────────

import os
import pickle
import straindesign as sd
from cobra.io import read_sbml_model
from cobra import Reaction

MODEL_PATH = "models/yeast9_anaerobic_biggids.xml"
OUT_DIR    = "results_xi_only"
os.makedirs(OUT_DIR, exist_ok=True)

ex_a    = "EX_glc__D_e"
ex_b    = "EX_xyl__D_e"
ex_arab = "EX_arab__L_e"
biomass_id = "GROWTH"

MAX_COST            = 55
MIN_GROWTH_PROTECT  = 0.1
MIN_GROWTH_SUPPRESS = 0.001
eps = 1e-4

MAX_SOLUTIONS       = 40
TIME_LIMIT          = 1800
NUM_SEEDS           = 5
SOLUTION_APPROACH   = sd.ANY
COMPRESSION_BACKEND = "efmtool_rref"   # sparse_rref overflows int64 on yeast9

_anaerobic_specific = [
    "EX_ergst_e", "EX_lanost_e", "EX_hdcea_e", "EX_zymst_e",
    "EX_44mzym_e", "EX_ergtetrol_e", "EX_ocdcea_e",
]

allowed_exports = {
    "EX_etoh_e", "EX_glyc_e", "EX_ac_e", "EX_succ_e", "EX_for_e",
    "EX_lac__L_e", "EX_lac__D_e", "EX_co2_e", "EX_h_e", "EX_gcald_e",
    "EX_pyr_e", "EX_etglyc_e", "EX_glx_e"
}


def add_rxn(model, rxn_id, name, stoich, lb=0.0, ub=999999.0):
    if rxn_id in [r.id for r in model.reactions]:
        rxn = model.reactions.get_by_id(rxn_id)
        rxn.subtract_metabolites({m: c for m, c in rxn.metabolites.items()})
    else:
        rxn = Reaction(rxn_id)
        model.add_reactions([rxn])
    rxn.name        = name
    rxn.lower_bound = lb
    rxn.upper_bound = ub
    rxn.add_metabolites({model.metabolites.get_by_id(mid): c
                         for mid, c in stoich.items()})
    return rxn


def build(condition):
    """Two-sugar model for 'aerobic' or 'anaerobic'."""
    model = read_sbml_model(MODEL_PATH)

    if condition == "aerobic":
        for rid in _anaerobic_specific:
            model.reactions.get_by_id(rid).lower_bound = 0.0
        model.reactions.get_by_id("EX_o2_e").lower_bound = -1000.0
    else:
        model.reactions.get_by_id("EX_o2_e").lower_bound = 0.0
        for rid in _anaerobic_specific:
            model.reactions.get_by_id(rid).lower_bound = -1000.0

    # the paper's knock-in — xylose isomerase only
    add_rxn(model, "XYLI1", "Xylose isomerase (Piromyces XI)",
            {"xyl__D_c": -1, "xylu__D_c": 1}, lb=0.0, ub=1000.0)

    for rxn in model.reactions:
        if rxn.id.startswith("EX_") and rxn.lower_bound >= 0:
            rxn.bounds = (0, 1000) if rxn.id in allowed_exports else (0, 0)

    model.reactions.get_by_id(ex_a).bounds    = (-1000, 0)
    model.reactions.get_by_id(ex_b).bounds    = (-1000, 0)
    model.reactions.get_by_id(ex_arab).bounds = (0, 0)
    model.reactions.ATPM.bounds       = (0, 1000)
    model.reactions.ATPM_copy2.bounds = (0, 1000)
    model.objective = biomass_id
    return model


def modules(model):
    """Two-input AND gate: grow on glc+xyl, not on either alone."""
    return [
        sd.SDModule(model, sd.SUPPRESS, constraints=[      # not glucose alone
            f"{biomass_id}>={MIN_GROWTH_SUPPRESS}",
            f"{ex_a} <= -{eps}", f"{ex_b} >= 0"]),
        sd.SDModule(model, sd.SUPPRESS, constraints=[      # not xylose alone
            f"{biomass_id}>={MIN_GROWTH_SUPPRESS}",
            f"{ex_b} <= -{eps}", f"{ex_a} >= 0"]),
        sd.SDModule(model, sd.PROTECT, constraints=[       # grow on both
            f"{biomass_id} >= {MIN_GROWTH_PROTECT}",
            f"{ex_a} <= -{eps}", f"{ex_b} <= -{eps}"]),
        sd.SDModule(model, sd.SUPPRESS, constraints=[      # glc not negligible
            f"{biomass_id} >= {MIN_GROWTH_SUPPRESS}",
            f"{ex_a} + 0.3 {biomass_id} >= 0"]),
        sd.SDModule(model, sd.SUPPRESS, constraints=[      # xyl not negligible
            f"{biomass_id} >= {MIN_GROWTH_SUPPRESS}",
            f"{ex_b} + 0.3 {biomass_id} >= 0"]),
    ]


if __name__ == "__main__":
    for condition in ("aerobic", "anaerobic"):
        out_pkl = f"{OUT_DIR}/validation_{condition}.pkl"
        if os.path.exists(out_pkl):
            print(f"{condition}: {out_pkl} exists, skipping.")
            continue

        print("=" * 60)
        print(f"XI-ONLY RUN — {condition.upper()}")
        print("=" * 60)
        model = build(condition)

        ki_cost = {"XYLI1": 1}
        sol = model.optimize()
        print(f"{condition} model — status: {sol.status}, "
              f"growth: {sol.objective_value:.4f}")
        print(f"KI candidates: {sorted(ki_cost)}")
        print(f"GNDA in model: {'GNDA' in model.reactions}")

        sols = sd.compute_strain_designs(
            model,
            sd_modules=modules(model),
            ki_cost=ki_cost,
            gene_kos=True,
            solution_approach=SOLUTION_APPROACH,
            max_cost=MAX_COST,
            solver="gurobi",
            max_solutions=MAX_SOLUTIONS,
            time_limit=TIME_LIMIT,
            num_seeds=NUM_SEEDS,
            compression_backend=COMPRESSION_BACKEND,
        )
        print(f"\n{condition}: found {sols.get_num_sols()} solutions.")
        with open(out_pkl, "wb") as f:
            pickle.dump(sols, f)
        print(f"Saved: {out_pkl}")

    print("\nXI-only runs complete.")
