# ─────────────────────────────────────────────────────────────────────────────
# run_pipeline.py
# Entry point for the full analysis pipeline.
# Edit USER SETTINGS below, then run:  python run_pipeline.py
# ─────────────────────────────────────────────────────────────────────────────

import os
import pickle
import pandas as pd

# ── user settings ─────────────────────────────────────────────────────────────
# Raw SD pkl outputs from straindesign — one or more per condition
SD_PKLS_AERO = ["results/combined_solutions_aerobic.pkl"]
SD_PKLS_ANA  = ["results/combined_solutions_anaerobic.pkl"]

OUT_DIR         = "results"
FIG_DIR         = "results/figures"
DESIGN_INDEX    = 454     # set to None to skip design analysis
CONDITION       = "aerobic"
SCORE_THRESHOLD = 0.05
MU_FIXED        = 0.1
PROGRESS_EVERY  = 50

RUN_HELPERS          = True
RUN_AND_GATE         = True
RUN_LEX_MIN          = True
RUN_DESIGN_ANALYSIS  = True
RUN_KO_REACTIVATION  = True
RUN_REMEIJER_INPUTS  = False  # set True if you want Remeijer input files
RUN_PLOTS            = True
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# derived paths — do not edit
SOLS_PKL_AERO   = f"{OUT_DIR}/combined_solutions_aerobic.pkl"
SOLS_PKL_ANA    = f"{OUT_DIR}/combined_solutions_anaerobic.pkl"
LEX_AERO        = f"{OUT_DIR}/lex_summary_aerobic.csv"
LEX_ANA         = f"{OUT_DIR}/lex_summary_anaerobic.csv"
AND_GATE_AERO   = f"{OUT_DIR}/and_gate_aerobic.csv"
AND_GATE_ANA    = f"{OUT_DIR}/and_gate_anaerobic.csv"

# ── model setup ───────────────────────────────────────────────────────────────
print("=" * 60)
print("MODEL SETUP")
print("=" * 60)
from model_setup import (
    model, model_anaerobic,
    ki_cost, ko_cost_in_reactions,
)
from and_gate import apply_kis_kos_inplace, run_and_gate
from lex_minimization import lex_min_uptake_all_permutations
# ── step 0: helpers — deduplicate and build tables ────────────────────────────
if RUN_HELPERS:
    print("\n" + "=" * 60)
    print("STEP 0: DEDUPLICATE + BUILD DESIGN TABLES")
    print("=" * 60)
    from helpers import process_condition

    print("\n  Aerobic...")
    designs_unique_aero, index_map_aero, sig_genes_aero = \
        process_condition(SD_PKLS_AERO, "aerobic", OUT_DIR)

    print("\n  Anaerobic...")
    designs_unique_ana, index_map_ana, sig_genes_ana = \
        process_condition(SD_PKLS_ANA, "anaerobic", OUT_DIR)

else:
    # load already-processed pkls
    print("\nLoading existing combined solutions...")
    from helpers import ko_signature, load_and_deduplicate

    with open(SOLS_PKL_AERO, "rb") as f:
        sols_aero = pickle.load(f)
    with open(SOLS_PKL_ANA, "rb") as f:
        sols_ana = pickle.load(f)

    designs_unique_aero = sols_aero.get_reaction_sd()
    designs_unique_ana  = sols_ana.get_reaction_sd()

print(f"\n  Aerobic:   {len(designs_unique_aero)} unique designs")
print(f"  Anaerobic: {len(designs_unique_ana)} unique designs")

# ── step 1: AND gate ──────────────────────────────────────────────────────────
if RUN_AND_GATE:
    print("\n" + "=" * 60)
    print("STEP 1: AND GATE VERIFICATION")
    print("=" * 60)

    for base_model, designs, label, out_path in [
        (model,           designs_unique_aero,
         "aerobic",   AND_GATE_AERO),
        (model_anaerobic, designs_unique_ana,
         "anaerobic", AND_GATE_ANA),
    ]:
        if os.path.exists(out_path):
            print(f"  {label}: {out_path} exists, skipping.")
            continue
        print(f"\n  Running {label}...")
        df = run_and_gate(base_model, designs, label,
                          progress_every=PROGRESS_EVERY)
        df.to_csv(out_path, index=False)
        n = df["passes_AND_gate"].sum()
        print(f"  {label}: {n}/{len(df)} pass "
              f"({100*n/len(df):.1f}%)")
        print(f"  Saved: {out_path}")

# ── step 2: lex minimization ──────────────────────────────────────────────────
if RUN_LEX_MIN:
    print("\n" + "=" * 60)
    print("STEP 2: LEXICOGRAPHIC MINIMIZATION")
    print("=" * 60)

    for base_model, designs, label in [
        (model,           designs_unique_aero, "aerobic"),
        (model_anaerobic, designs_unique_ana,  "anaerobic"),
    ]:
        out_summary = f"{OUT_DIR}/lex_summary_{label}.csv"
        out_details = f"{OUT_DIR}/lex_details_{label}.csv"

        if os.path.exists(out_summary) and os.path.exists(out_details):
            print(f"  {label}: results exist, skipping.")
            continue

        print(f"\n  Running {label}...")
        df_summary, df_details = lex_min_uptake_all_permutations(
            base_model     = base_model,
            designs_unique = designs,
            ki_list        = list(ki_cost.keys()),
            ko_list        = list(ko_cost_in_reactions.keys()),
            mu_fixed       = MU_FIXED,
            progress_every = PROGRESS_EVERY,
        )
        df_summary.to_csv(out_summary, index=False)
        df_details.to_csv(out_details, index=False)
        print(f"  Saved: {out_summary}")
        print(f"  Saved: {out_details}")

        ranked = (df_summary[df_summary["feasible"]]
                  .sort_values("balance_score_min", ascending=False)
                  .head(5))
        print(f"\n  Top 5 ({label}):")
        print(ranked[["design_index", "n_kis", "n_kos",
                       "balance_score_min"]].to_string(index=False))

    # update design tables with balance scores now that lex is done
    from helpers import build_design_table
    if RUN_HELPERS:
        for label, designs, index_map, sig_genes in [
            ("aerobic",   designs_unique_aero,
             index_map_aero, sig_genes_aero),
            ("anaerobic", designs_unique_ana,
             index_map_ana,  sig_genes_ana),
        ]:
            lex_csv  = f"{OUT_DIR}/lex_summary_{label}.csv"
            tsv_path = f"{OUT_DIR}/design_table_{label}.tsv"
            df_table = build_design_table(designs, index_map, sig_genes)
            df_lex   = pd.read_csv(lex_csv)
            df_table = df_table.merge(
                df_lex[["design_index", "balance_score_min"]].rename(
                    columns={"design_index": "reaction_design_index"}),
                on="reaction_design_index", how="left"
            )
            df_table.to_csv(tsv_path, sep="\t", index=False)
            print(f"  Updated design table with scores: {tsv_path}")

# ── step 3: design analysis ───────────────────────────────────────────────────
if RUN_DESIGN_ANALYSIS and DESIGN_INDEX is not None:
    print("\n" + "=" * 60)
    print(f"STEP 3: DESIGN ANALYSIS "
          f"(index={DESIGN_INDEX}, condition={CONDITION})")
    print("=" * 60)

    from design_analysis import (
        split_reversible_reactions,
    )
    from and_gate import apply_kis_kos_inplace
    from cobra.io import write_sbml_model
    from cobra.flux_analysis import pfba

    designs    = (designs_unique_aero if CONDITION == "aerobic"
                  else designs_unique_ana)
    base_model = model if CONDITION == "aerobic" else model_anaerobic
    design     = designs[DESIGN_INDEX]

    kis = sorted([rid for rid, v in design.items() if v is not None and v > 0])
    kos = sorted([rid for rid, v in design.items() if v is not None and v < 0])
    print(f"  KIs ({len(kis)}): {kis}")
    print(f"  KOs ({len(kos)}): {kos}")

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
    print(f"  Pre-split: status={sol_check.status}, "
          f"growth={sol_check.objective_value:.4f}")

    out_unsplit = f"models/design_{DESIGN_INDEX}_unsplit_{CONDITION}.xml"
    out_split   = f"models/design_{DESIGN_INDEX}_split_{CONDITION}.xml"
    out_fluxes  = f"{OUT_DIR}/design_{DESIGN_INDEX}_fluxes_{CONDITION}.csv"

    os.makedirs("models", exist_ok=True)
    write_sbml_model(model_design, out_unsplit)
    print(f"  Saved: {out_unsplit}")

    model_split = model_design.copy()
    model_split = split_reversible_reactions(model_split)
    write_sbml_model(model_split, out_split)
    print(f"  Saved: {out_split}")
    model_flux = model_design.copy()
    model_flux.reactions.GROWTH.bounds = (MU_FIXED, MU_FIXED)
    model_flux.objective               = "GROWTH"
    sol_pfba = pfba(model_flux)

    # fluxes is a named Series — check the actual column name
    flux_df = sol_pfba.fluxes.reset_index()
    print(flux_df.columns.tolist())  # debug: see what columns are called

    # rename whatever the second column is called to "flux"
    flux_df.columns = ["reaction_id", "flux"]

    flux_df["flux_normalized"] = flux_df["flux"] / MU_FIXED
    flux_df["subsystem"] = flux_df["reaction_id"].map(
        lambda rid: getattr(model_flux.reactions.get_by_id(rid),
                            "subsystem", "")
        if rid in {r.id for r in model_flux.reactions} else ""
    )
    flux_df.to_csv(out_fluxes, index=False)
    print(f"  Saved: {out_fluxes}")
# ── step 4: KO reactivation ───────────────────────────────────────────────────
if RUN_KO_REACTIVATION and DESIGN_INDEX is not None:
    print("\n" + "=" * 60)
    print(f"STEP 4: KO REACTIVATION "
          f"(index={DESIGN_INDEX}, condition={CONDITION})")
    print("=" * 60)

    from ko_reactivation import (
        check_and_gate, passes_and_gate, print_scenario_results
    )

    designs    = (designs_unique_aero if CONDITION == "aerobic"
                  else designs_unique_ana)
    base_model = model if CONDITION == "aerobic" else model_anaerobic
    design     = designs[DESIGN_INDEX]
    kos        = sorted([rid for rid, v in design.items()
                         if v is not None and v < 0])

    print("\n  Baseline AND gate:")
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
        m.objective           = "GROWTH"
        m.objective.direction = "max"
        baseline = check_and_gate(m)
        print_scenario_results(baseline)
        print(f"  Passes: {passes_and_gate(baseline)}")

    print(f"\n  {'KO':<30} {'AND gate':>10}  {'scenarios broken'}")
    print("  " + "-" * 68)

    for ko_to_restore in kos:
        try:
            orig_bounds = base_model.reactions.get_by_id(
                ko_to_restore).bounds
        except Exception:
            orig_bounds = (0.0, 1000.0)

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
            m.objective           = "GROWTH"
            m.objective.direction = "max"
            m.reactions.get_by_id(ko_to_restore).bounds = orig_bounds
            results = check_and_gate(m)
            passes  = passes_and_gate(results)
            broken  = []
            for name, (grows, mu) in results.items():
                if name == "ABC" and not grows:
                    broken.append("ABC(no growth)")
                elif name != "ABC" and grows:
                    broken.append(f"{name}(grows)")
            print(f"  {ko_to_restore:<28} {str(passes):>10}  "
                  f"{', '.join(broken) if broken else 'none'}")

# ── step 5: Remeijer inputs ───────────────────────────────────────────────────
if RUN_REMEIJER_INPUTS:
    print("\n" + "=" * 60)
    print("STEP 5: REMEIJER INPUT GENERATION")
    print("=" * 60)
    from remeijer_inputs import (
        split_reversible_reactions,
        write_remeijer_xlsx,
    )
    from cobra.io import read_sbml_model, write_sbml_model

    SPLIT_AERO = "models/yeast9_biggids_split_aero_base.xml"
    SPLIT_ANA  = "models/yeast9_biggids_split_ana_base.xml"
    INPUT_DIR  = "input_files/designs"
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs("models",  exist_ok=True)

    for base_model, split_path, label in [
        (model,           SPLIT_AERO, "aero"),
        (model_anaerobic, SPLIT_ANA,  "ana"),
    ]:
        if not os.path.exists(split_path):
            print(f"\n  Generating split model — {label}...")
            split = base_model.copy()
            split = split_reversible_reactions(split)
            write_sbml_model(split, split_path)
            print(f"  Saved: {split_path}")
        else:
            print(f"  Split model exists: {split_path}")

    split_model_aero = read_sbml_model(SPLIT_AERO)
    split_model_ana  = read_sbml_model(SPLIT_ANA)

    for designs, split_model, label in [
        (designs_unique_aero, split_model_aero, "aero"),
        (designs_unique_ana,  split_model_ana,  "ana"),
    ]:
        print(f"\n  Generating xlsx files — {label}...")
        n_written = n_skipped = 0
        for design_idx, design in enumerate(designs):
            written = write_remeijer_xlsx(
                design_idx=design_idx, design=design,
                split_model=split_model,
                ki_list=list(ki_cost.keys()),
                ko_list=list(ko_cost_in_reactions.keys()),
                label=label, out_dir=INPUT_DIR,
            )
            if written:
                n_written += 1
            else:
                n_skipped += 1
            if (design_idx + 1) % 50 == 0 or \
                    design_idx == len(designs) - 1:
                print(f"  {design_idx+1}/{len(designs)} "
                      f"(written={n_written}, "
                      f"skipped={n_skipped})", end="\r")
        print()
        print(f"  Done — written={n_written}, skipped={n_skipped}")

# ── step 6: plots ─────────────────────────────────────────────────────────────
if RUN_PLOTS:
    print("\n" + "=" * 60)
    print("STEP 6: PLOTS")
    print("=" * 60)

    # patch settings used by plots_06
    import plots
    plots.DESIGN_INDEX    = DESIGN_INDEX
    plots.SCORE_THRESHOLD = SCORE_THRESHOLD
    plots.LEX_AERO        = LEX_AERO
    plots.LEX_ANA         = LEX_ANA
    plots.SOLS_AERO       = SOLS_PKL_AERO
    plots.SOLS_ANA        = SOLS_PKL_ANA
    plots.FIG_DIR         = FIG_DIR

    # pass already-loaded objects to avoid reloading
    plots.designs_unique_aero = designs_unique_aero
    plots.designs_unique_ana  = designs_unique_ana
    plots.rxn_sub_aero        = {
        r.id: (getattr(r, "subsystem", "") or "Unknown")
        for r in model.reactions}
    plots.rxn_sub_ana         = {
        r.id: (getattr(r, "subsystem", "") or "Unknown")
        for r in model_anaerobic.reactions}

    plots.main()

print("\n" + "=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)