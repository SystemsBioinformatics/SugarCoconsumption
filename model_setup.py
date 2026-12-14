# ─────────────────────────────────────────────────────────────────────────────
# 00_model_setup.py
# Loads the base yeast model, sets up aerobic and anaerobic conditions,
# adds all heterologous KI reactions, and defines intervention costs.
# Run this first — all other scripts import from it or use its outputs.
#
# Outputs (in-memory, imported by other scripts):
#   model            : aerobic cobra model with KIs added
#   model_anaerobic  : anaerobic cobra model with KIs added
#   ki_cost          : {rxn_id: 1} for all KI candidates
#   ko_cost_in_reactions : {rxn_id: 1} for all reactions
#   added_as_ki      : list of KI reaction IDs
# ─────────────────────────────────────────────────────────────────────────────

from cobra.io import read_sbml_model
from cobra import Reaction, Metabolite

# ── paths ─────────────────────────────────────────────────────────────────────
MODEL_PATH = "models/yeast9_anaerobic_biggids.xml"

# ─────────────────────────────────────────────────────────────────────────────
# 1. HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def get_or_create_met(model, met_id, name=None):
    try:
        return model.metabolites.get_by_id(met_id)
    except KeyError:
        comp = met_id.split("_")[-1] if "_" in met_id else "c"
        m = Metabolite(met_id, name=name or met_id, compartment=comp)
        model.add_metabolites([m])
        return m


def add_rxn(model, rxn_id, name, stoich, lb=0.0, ub=1000.0):
    if rxn_id in [r.id for r in model.reactions]:
        rxn = model.reactions.get_by_id(rxn_id)
        rxn.subtract_metabolites({m: c for m, c in rxn.metabolites.items()})
    else:
        rxn = Reaction(rxn_id)
        model.add_reactions([rxn])
    rxn.name         = name
    rxn.lower_bound  = lb
    rxn.upper_bound  = ub
    rxn.add_metabolites({get_or_create_met(model, mid): c
                         for mid, c in stoich.items()})
    return rxn


def add_ki_reactions(model):
    """Add all heterologous KI reactions to a model (in-place)."""

    # shared Weimberg/Dahms oxidative steps
    add_rxn(model, "XYLOR", "D-xylose:NADP+ 1-oxidoreductase",
            {"nad_c": -1, "xyl__D_c": -1, "h_c": 1,
             "nadh_c": 1, "xylnact__D_c": 1})
    add_rxn(model, "XYLLN", "D-xylono-1,4-lactone lactonohydrolase",
            {"h2o_c": -1, "xylnact__D_c": -1, "dxylnt_c": 1})
    add_rxn(model, "DXYLTD", "D-xylonate dehydratase",
            {"dxylnt_c": -1, "2ddara_c": 1, "h2o_c": 1})

    # Weimberg-specific
    add_rxn(model, "2D3DDAD", "2-dehydro-3-deoxy-D-arabinonate dehydratase",
            {"2ddara_c": -1, "25dop_c": 1, "h2o_c": 1})
    add_rxn(model, "2OGSAD", "2-oxoglutarate semialdehyde dehydrogenase",
            {"25dop_c": -1, "h2o_c": -1, "nadp_c": -1,
             "akg_c": 1, "h_c": 2, "nadph_c": 1})

    # Dahms-specific
    add_rxn(model, "2DDARAA", "2-dehydro-3-deoxy-D-arabinonate aldolase",
            {"2ddara_c": -1, "gcald_c": 1, "pyr_c": 1})
    add_rxn(model, "GLAC", "glycolaldehyde:NAD+ oxidoreductase",
            {"gcald_c": -1, "nad_c": -1, "h2o_c": -1,
             "glyclt_c": 1, "h_c": 1, "nadh_c": 1})

    # xylose isomerase route
    add_rxn(model, "XYLI1", "Xylose isomerase",
            {"xyl__D_c": -1, "xylu__D_c": 1},
            lb=0.0, ub=1000.0)

    # arabinose bacterial pathway
    add_rxn(model, "ARAI",   "L-arabinose isomerase",
            {"arab__L_c": -1, "rbl__L_c": 1})
    add_rxn(model, "RBK_L1", "L-ribulokinase",
            {"atp_c": -1, "rbl__L_c": -1,
             "adp_c": 1, "h_c": 1, "ru5p__L_c": 1})
    add_rxn(model, "RBP4E",  "L-ribulose-phosphate 4-epimerase",
            {"ru5p__L_c": -1, "xu5p__D_c": 1})

    # fungal arabinose reactions
    add_rxn(model, "ABTD",  "L-arabinitol 4-dehydrogenase",
            {"abt_c": -1, "nad_c": -1, "h_c": 1,
             "nadh_c": 1, "xylu__L_c": 1})
    add_rxn(model, "XYLUR", "L-xylulose reductase",
            {"h_c": -1, "nadph_c": -1, "xylu__L_c": -1,
             "nadp_c": 1, "xylt_c": 1})

    # Dahms glycolaldehyde branch (KO candidate, not KI)
    add_rxn(model, "GLAETH", "glycolaldehyde to ethylene glycol",
            {"gcald_c": -1, "nadh_c": -1, "h_c": -1,
             "etglyc_c": 1, "nad_c": 1})

    # etglyc export pathway
    met_c = model.metabolites.get_by_id("etglyc_c")
    met_e = Metabolite(
        id="etglyc_e",
        name=(met_c.name or "etglyc") + " (extracellular)",
        formula=met_c.formula,
        compartment="e"
    )
    model.add_metabolites([met_e])

    t = Reaction("ETGLYCt")
    t.name        = "etglyc transport (e <-> c)"
    t.lower_bound = 0.0
    t.upper_bound = 1000.0
    t.add_metabolites({met_e: -1.0, met_c: 1.0})
    model.add_reactions([t])

    ex = Reaction("EX_etglyc_e")
    ex.name        = "Exchange etglyc"
    ex.lower_bound = 0.0
    ex.upper_bound = 1000.0
    ex.add_metabolites({met_e: -1.0})
    model.add_reactions([ex])

    return model


def setup_exports(model):
    """Set allowed export reactions (in-place)."""
    allowed_exports = {
        "EX_etoh_e", "EX_glyc_e", "EX_ac_e", "EX_succ_e", "EX_for_e",
        "EX_lac__L_e", "EX_lac__D_e", "EX_co2_e", "EX_h_e", "EX_gcald_e",
        "EX_pyr_e", "EX_etglyc_e", "EX_glx_e"
    }
    for rxn in model.reactions:
        if rxn.id.startswith("EX_") and rxn.lower_bound >= 0:
            rxn.bounds = (0, 1000) if rxn.id in allowed_exports else (0, 0)
    return model


def setup_sugar_uptake(model):
    """Set sugar uptake bounds and objective (in-place)."""
    model.reactions.EX_glc__D_e.bounds  = (-1000, 0)
    model.reactions.EX_xyl__D_e.bounds  = (-1000, 0)
    model.reactions.EX_arab__L_e.bounds = (-1000, 0)
    model.reactions.ATPM.bounds         = (0, 1000)
    model.reactions.ATPM_copy2.bounds   = (0, 1000)
    model.objective = "GROWTH"
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 2. BUILD AEROBIC MODEL
# ─────────────────────────────────────────────────────────────────────────────

print("Loading base model...")
model = read_sbml_model(MODEL_PATH)

print("Setting up aerobic conditions...")
_anaerobic_specific = [
    "EX_ergst_e", "EX_lanost_e", "EX_hdcea_e", "EX_zymst_e",
    "EX_44mzym_e", "EX_ergtetrol_e", "EX_ocdcea_e",
]
for rid in _anaerobic_specific:
    model.reactions.get_by_id(rid).lower_bound = 0.0
model.reactions.get_by_id("EX_o2_e").lower_bound = -1000.0

add_ki_reactions(model)
setup_exports(model)
setup_sugar_uptake(model)

# ─────────────────────────────────────────────────────────────────────────────
# 3. BUILD ANAEROBIC MODEL
# ─────────────────────────────────────────────────────────────────────────────

print("Setting up anaerobic conditions...")
model_anaerobic = read_sbml_model(MODEL_PATH)

model_anaerobic.reactions.get_by_id("EX_o2_e").lower_bound = 0.0
for rid in _anaerobic_specific:
    model_anaerobic.reactions.get_by_id(rid).lower_bound = -1000.0

add_ki_reactions(model_anaerobic)
setup_exports(model_anaerobic)
setup_sugar_uptake(model_anaerobic)

# ─────────────────────────────────────────────────────────────────────────────
# 4. INTERVENTION COSTS
# ─────────────────────────────────────────────────────────────────────────────

added_as_ki = [
    "XYLI1", "XYLOR", "XYLLN", "DXYLTD",
    "2D3DDAD", "2OGSAD", "2DDARAA", "GLAC",
    "ARAI", "RBK_L1", "RBP4E", "ABTD", "XYLUR",
]

ki_cost              = {rid: 1 for rid in added_as_ki}
ko_cost_in_reactions = {r.id: 1 for r in model.reactions}

# ─────────────────────────────────────────────────────────────────────────────
# 5. SANITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

for label, m in [("Aerobic", model), ("Anaerobic", model_anaerobic)]:
    sol = m.optimize()
    print(f"{label} model — status: {sol.status}, "
          f"growth: {sol.objective_value:.4f}")

print("Model setup complete.")