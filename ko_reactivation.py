# ─────────────────────────────────────────────────────────────────────────────
# 04_ko_reactivation.py
# Tests what happens when each KO in a selected design is reactivated
# (bounds restored to original). Checks if the AND gate is still satisfied.
#
# User settings at the top of the file.
#
# Inputs:
#   results/combined_solutions_aerobic.pkl  (or anaerobic)
#
# Outputs:
#   printed results only
# ─────────────────────────────────────────────────────────────────────────────

import pickle
from model_setup import (
    model, model_anaerobic,
    ki_cost, ko_cost_in_reactions,
)
from and_gate import apply_kis_kos_inplace, SCENARIOS

# ── user settings ─────────────────────────────────────────────────────────────
DESIGN_INDEX = 454
CONDITION    = "aerobic"
MU_EPS       = 1e-9
# ─────────────────────────────────────────────────────────────────────────────

SOLS_PKL = f"results/combined_solutions_{CONDITION}.pkl"
EX_GLC   = "EX_glc__D_e"
EX_XYL   = "EX_xyl__D_e"
EX_ARAB  = "EX_arab__L_e"
BIOMASS  = "GROWTH"

# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def to_float_or_nan(x):
    return float(x) if x is not None else float("nan")


def check_and_gate(m):
    """
    Check AND gate on a model that already has design applied.
    Returns dict of {scenario: grows}.
    """
    results = {}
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
            results[name] = (grows, mu)
    return results


def passes_and_gate(scenario_results):
    return (
        scenario_results.get("ABC", (False,))[0]
        and not scenario_results.get("A",  (False,))[0]
        and not scenario_results.get("B",  (False,))[0]
        and not scenario_results.get("C",  (False,))[0]
        and not scenario_results.get("AB", (False,))[0]
        and not scenario_results.get("AC", (False,))[0]
        and not scenario_results.get("BC", (False,))[0]
    )


def print_scenario_results(scenario_results):
    for name, (grows, mu) in scenario_results.items():
        print(f"    {name:<5} grows={grows}  mu={mu:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

print(f"Loading {CONDITION} solutions...")
with open(SOLS_PKL, "rb") as f:
    sols = pickle.load(f)
designs_unique = sols.get_reaction_sd()

design = designs_unique[DESIGN_INDEX]
kos    = sorted([rid for rid, v in design.items() if v is not None and v < 0])
kis    = sorted([rid for rid, v in design.items() if v is not None and v > 0])

print(f"\nDesign {DESIGN_INDEX} ({CONDITION}):")
print(f"  KIs ({len(kis)}): {kis}")
print(f"  KOs ({len(kos)}): {kos}")

base_model = model if CONDITION == "aerobic" else model_anaerobic

# ── 1. baseline AND gate check ────────────────────────────────────────────────
print("\n── Baseline AND gate ──")
with base_model as m:
    try:
        m.solver.problem.Params.OutputFlag = 0
    except Exception:
        pass

    apply_kis_kos_inplace(
        m, design,
        ki_list=list(ki_cost.keys()),
        ko_list=list(ko_cost_in_reactions.keys()),
        ki_bounds=(0.0, 1000.0),
        ki_off_bounds=(0.0, 0.0),
        ko_bounds=(0.0, 0.0),
    )
    m.objective           = BIOMASS
    m.objective.direction = "max"

    baseline = check_and_gate(m)
    print_scenario_results(baseline)
    print(f"  Passes AND gate: {passes_and_gate(baseline)}")

# ── 2. reactivate each KO one at a time ──────────────────────────────────────
print("\n── KO reactivation analysis ──")
print(f"{'KO':<30} {'AND gate':>10}  {'scenarios broken'}")
print("-" * 70)

for ko_to_restore in kos:
    # get original bounds from base model
    try:
        orig_bounds = base_model.reactions.get_by_id(ko_to_restore).bounds
    except Exception:
        orig_bounds = (0.0, 1000.0)

    with base_model as m:
        try:
            m.solver.problem.Params.OutputFlag = 0
        except Exception:
            pass

        # apply full design
        apply_kis_kos_inplace(
            m, design,
            ki_list=list(ki_cost.keys()),
            ko_list=list(ko_cost_in_reactions.keys()),
            ki_bounds=(0.0, 1000.0),
            ki_off_bounds=(0.0, 0.0),
            ko_bounds=(0.0, 0.0),
        )
        m.objective           = BIOMASS
        m.objective.direction = "max"

        # restore this one KO
        m.reactions.get_by_id(ko_to_restore).bounds = orig_bounds

        results = check_and_gate(m)
        passes  = passes_and_gate(results)

        # which scenarios are now broken (grow when they shouldn't,
        # or don't grow when they should)
        broken = []
        for name, (grows, mu) in results.items():
            if name == "ABC" and not grows:
                broken.append(f"ABC(no growth)")
            elif name != "ABC" and grows:
                broken.append(f"{name}(grows)")

        broken_str = ", ".join(broken) if broken else "none"
        print(f"  {ko_to_restore:<28} {str(passes):>10}  {broken_str}")

print("\nDone.")