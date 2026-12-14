# ─────────────────────────────────────────────────────────────────────────────
# run_sd_aerobic.py
# Runs strain design (SD) for aerobic co-consumption of glucose, xylose,
# and arabinose in S. cerevisiae.
#
#
# Outputs:
#   results/combined_solutions_aerobic.pkl
# ─────────────────────────────────────────────────────────────────────────────

import os
import pickle
import straindesign as sd
from cobra.io import read_sbml_model
from cobra import Reaction, Metabolite

# ── paths ─────────────────────────────────────────────────────────────────────
MODEL_PATH = "models/yeast9_anaerobic_biggids.xml"
OUT_PKL    = "results/combined_solutions_aerobic.pkl"
os.makedirs("results", exist_ok=True)

# ── SD settings ───────────────────────────────────────────────────────────────
ex_a  = "EX_glc__D_e"
ex_b  = "EX_xyl__D_e"
ex_c = "EX_arab__L_e"
biomass_id = "GROWTH"

MAX_COST    = 55
MIN_GROWTH_PROTECT  = 0.1
MIN_GROWTH_SUPPRESS = 0.001
eps = 1e-4
NUM_SOLS    = 500

# ─────────────────────────────────────────────────────────────────────────────
# 1. MODEL SETUP
# ─────────────────────────────────────────────────────────────────────────────

def get_or_create_met(model, met_id, name=None):
    try:
        return model.metabolites.get_by_id(met_id)
    except KeyError:
        comp = met_id.split("_")[-1] if "_" in met_id else "c"
        m = Metabolite(met_id, name=name or met_id, compartment=comp)
        model.add_metabolites([m])
        return m


def add_rxn(model, rxn_id, name, stoich, lb=0.0, ub=999999.0):
    if rxn_id in [r.id for r in model.reactions]:
        rxn = model.reactions.get_by_id(rxn_id)
        rxn.subtract_metabolites(
            {m: c for m, c in rxn.metabolites.items()})
    else:
        rxn = Reaction(rxn_id)
        model.add_reactions([rxn])
    rxn.name        = name
    rxn.lower_bound = lb
    rxn.upper_bound = ub
    rxn.add_metabolites({get_or_create_met(model, mid): c
                         for mid, c in stoich.items()})
    return rxn


print("Loading model...")
model = read_sbml_model(MODEL_PATH)

# aerobic conditions
print("Setting up aerobic conditions...")
_anaerobic_specific = [
    "EX_ergst_e", "EX_lanost_e", "EX_hdcea_e", "EX_zymst_e",
    "EX_44mzym_e", "EX_ergtetrol_e", "EX_ocdcea_e",
]
for rid in _anaerobic_specific:
    model.reactions.get_by_id(rid).lower_bound = 0.0
model.reactions.get_by_id("EX_o2_e").lower_bound = -1000.0

# heterologous KI reactions
print("Adding heterologous KI reactions...")
add_rxn(model, "XYLOR", "D-xylose:NADP+ 1-oxidoreductase",
        {"nad_c": -1, "xyl__D_c": -1, "h_c": 1,
         "nadh_c": 1, "xylnact__D_c": 1})
add_rxn(model, "XYLLN", "D-xylono-1,4-lactone lactonohydrolase",
        {"h2o_c": -1, "xylnact__D_c": -1, "dxylnt_c": 1})
add_rxn(model, "DXYLTD", "D-xylonate dehydratase",
        {"dxylnt_c": -1, "2ddara_c": 1, "h2o_c": 1})
add_rxn(model, "2D3DDAD", "2-dehydro-3-deoxy-D-arabinonate dehydratase",
        {"2ddara_c": -1, "25dop_c": 1, "h2o_c": 1})
add_rxn(model, "2OGSAD", "2-oxoglutarate semialdehyde dehydrogenase",
        {"25dop_c": -1, "h2o_c": -1, "nadp_c": -1,
         "akg_c": 1, "h_c": 2, "nadph_c": 1})
add_rxn(model, "2DDARAA", "2-dehydro-3-deoxy-D-arabinonate aldolase",
        {"2ddara_c": -1, "gcald_c": 1, "pyr_c": 1})
add_rxn(model, "GLAC", "glycolaldehyde:NAD+ oxidoreductase",
        {"gcald_c": -1, "nad_c": -1, "h2o_c": -1,
         "glyclt_c": 1, "h_c": 1, "nadh_c": 1})
add_rxn(model, "XYLI1", "Xylose isomerase",
        {"xyl__D_c": -1, "xylu__D_c": 1}, lb=0.0, ub=1000.0)
add_rxn(model, "ARAI", "L-arabinose isomerase",
        {"arab__L_c": -1, "rbl__L_c": 1})
add_rxn(model, "RBK_L1", "L-ribulokinase",
        {"atp_c": -1, "rbl__L_c": -1,
         "adp_c": 1, "h_c": 1, "ru5p__L_c": 1})
add_rxn(model, "RBP4E", "L-ribulose-phosphate 4-epimerase",
        {"ru5p__L_c": -1, "xu5p__D_c": 1})
add_rxn(model, "ABTD", "L-arabinitol 4-dehydrogenase",
        {"abt_c": -1, "nad_c": -1, "h_c": 1,
         "nadh_c": 1, "xylu__L_c": 1})
add_rxn(model, "XYLUR", "L-xylulose reductase",
        {"h_c": -1, "nadph_c": -1, "xylu__L_c": -1,
         "nadp_c": 1, "xylt_c": 1})
add_rxn(model, "GLAETH", "glycolaldehyde to ethylene glycol",
        {"gcald_c": -1, "nadh_c": -1, "h_c": -1,
         "etglyc_c": 1, "nad_c": 1})

# etglyc export
met_c = model.metabolites.get_by_id("etglyc_c")
met_e = Metabolite(
    id="etglyc_e",
    name=(met_c.name or "etglyc") + " (extracellular)",
    formula=met_c.formula, compartment="e")
model.add_metabolites([met_e])
t = Reaction("ETGLYCt")
t.name = "etglyc transport (e <-> c)"
t.lower_bound = 0.0
t.upper_bound = 1000.0
t.add_metabolites({met_e: -1.0, met_c: 1.0})
model.add_reactions([t])
ex = Reaction("EX_etglyc_e")
ex.name = "Exchange etglyc"
ex.lower_bound = 0.0
ex.upper_bound = 1000.0
ex.add_metabolites({met_e: -1.0})
model.add_reactions([ex])

# allowed exports
allowed_exports = {
    "EX_etoh_e", "EX_glyc_e", "EX_ac_e", "EX_succ_e", "EX_for_e",
    "EX_lac__L_e", "EX_lac__D_e", "EX_co2_e", "EX_h_e", "EX_gcald_e",
    "EX_pyr_e", "EX_etglyc_e", "EX_glx_e"
}
for rxn in model.reactions:
    if rxn.id.startswith("EX_") and rxn.lower_bound >= 0:
        rxn.bounds = (0, 1000) if rxn.id in allowed_exports else (0, 0)

# sugar uptake and objective
model.reactions.EX_glc__D_e.bounds  = (-1000, 0)
model.reactions.EX_xyl__D_e.bounds  = (-1000, 0)
model.reactions.EX_arab__L_e.bounds = (-1000, 0)
model.reactions.ATPM.bounds         = (0, 1000)
model.reactions.ATPM_copy2.bounds   = (0, 1000)
model.objective = "GROWTH"

# intervention costs
added_as_ki = [
    "XYLI1", "XYLOR", "XYLLN", "DXYLTD",
    "2D3DDAD", "2OGSAD", "2DDARAA", "GLAC",
    "ARAI", "RBK_L1", "RBP4E", "ABTD", "XYLUR",
]
ki_cost = {
    rid :1
    for rid in added_as_ki
}

# sanity check
sol = model.optimize()
print(f"Aerobic model — status: {sol.status}, "
      f"growth: {sol.objective_value:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# STRAIN DESIGN
# ─────────────────────────────────────────────────────────────────────────────


module_a_infeasible = sd.SDModule(
    model, sd.SUPPRESS,
    constraints = [
        f"{biomass_id}>={MIN_GROWTH_SUPPRESS}",
        f"{ex_a} <= -{eps}",
        f"{ex_b} >= 0",
        f"{ex_c} >= 0",
    ]
)
module_b_infeasible = sd.SDModule(
    model, sd.SUPPRESS,
    constraints = [
        f"{biomass_id}>={MIN_GROWTH_SUPPRESS}",
        f"{ex_b} <= -{eps}",
        f"{ex_a} >= 0",
        f"{ex_c} >= 0",
    ]
)
module_c_infeasible = sd.SDModule(
    model, sd.SUPPRESS,
    constraints = [
        f"{biomass_id}>={MIN_GROWTH_SUPPRESS}",
        f"{ex_c} <= -{eps}",
        f"{ex_a} >= 0",
        f"{ex_b} >= 0",
    ]
)

module_ab_infeasible = sd.SDModule(
    model, sd.SUPPRESS,
    constraints = [
        f"{biomass_id}>={MIN_GROWTH_SUPPRESS}",
        f"{ex_a} <= -{eps}",
        f"{ex_b} <= -{eps}",
        f"{ex_c} >= 0",
    ]
)

module_ac_infeasible = sd.SDModule(
    model, sd.SUPPRESS,
    constraints = [
        f"{biomass_id}>={MIN_GROWTH_SUPPRESS}",
        f"{ex_a} <= -{eps}",
        f"{ex_c} <= -{eps}",
        f"{ex_b} >= 0",
    ]
)

module_bc_infeasible = sd.SDModule(
    model, sd.SUPPRESS,
    constraints = [
        f"{biomass_id}>={MIN_GROWTH_SUPPRESS}",
        f"{ex_b} <= -{eps}",
        f"{ex_c} <= -{eps}",
        f"{ex_a} >= 0",
    ]
)

module_keep_three = sd.SDModule(
    model, sd.PROTECT,
    constraints=[
        f"{biomass_id} >= {MIN_GROWTH_PROTECT}",
        f"{ex_a} <= -{eps}", 
        f"{ex_b} <= -{eps}",
        f"{ex_c} <= -{eps}"
    ]
)

module_a_not_low = sd.SDModule(
    model, sd.SUPPRESS,
    constraints=[
        f"{biomass_id} >= {MIN_GROWTH_SUPPRESS}",
        f"{ex_a} + 0.3 {biomass_id} >= 0"]
)

module_b_not_low = sd.SDModule(
    model, sd.SUPPRESS,
    constraints=[
        f"{biomass_id} >= {MIN_GROWTH_SUPPRESS}",
        f"{ex_b} + 0.3 {biomass_id} >= 0"]
)

module_c_not_low = sd.SDModule(
    model, sd.SUPPRESS,
    constraints=[
        f"{biomass_id} >= {MIN_GROWTH_SUPPRESS}",
        f"{ex_c} + 0.3 {biomass_id} >= 0"]
)

print("Running strain design — aerobic...")

sols = sd.compute_strain_designs(
    model,
    sd_modules=[module_a_infeasible, module_b_infeasible, module_c_infeasible, 
                module_ab_infeasible, module_ac_infeasible, module_bc_infeasible,
                module_keep_three, module_a_not_low, module_b_not_low, module_c_not_low],
    ki_cost=ki_cost,
    gene_kos=True,
    solution_approach = sd.ANY,
    max_cost=55, 
    solver = "gurobi",        
    max_solutions=40,
    time_limit=1800,
    
)

print(f"\nFound {sols.get_num_sols()} solutions.")

with open(OUT_PKL, "wb") as f:
    pickle.dump(sols, f)
print(f"Saved: {OUT_PKL}")