# ─────────────────────────────────────────────────────────────────────────────
# helpers.py
# Processes a raw SD pkl output into analysis-ready tables.
#
# Usage:
#   python helpers.py \
#       --aerobic   results/sd_output_aerobic.pkl \
#       --anaerobic results/sd_output_anaerobic.pkl \
#       --out       results/
#
# If you have multiple pkl files per condition (e.g. from multiple SD runs),
# pass them all:
#   python helpers.py \
#       --aerobic   results/sd_run1.pkl results/sd_run2.pkl \
#       --anaerobic results/sd_ana.pkl \
#       --out       results/
#
# Produces:
#   results/combined_solutions_aerobic.pkl
#   results/combined_solutions_anaerobic.pkl
#   results/design_table_aerobic.tsv
#   results/design_table_anaerobic.tsv
# ─────────────────────────────────────────────────────────────────────────────

import os
import copy
import pickle
import pandas as pd


# ── core functions ────────────────────────────────────────────────────────────

def ko_signature(sol_dict):
    """Canonical KO-only signature for a reaction design dict."""
    kos = [rid for rid, v in sol_dict.items() if v is not None and v < 0]
    return tuple(sorted(kos))


def load_and_deduplicate(pkl_paths):
    """
    Load one or more SD pkl files, pool all designs, deduplicate by KO
    signature. For each unique reaction signature all gene designs are
    collected (handles isozyme alternatives automatically).

    Parameters
    ----------
    pkl_paths : list of str

    Returns
    -------
    combined      : SDSolutions with deduplicated reaction_sd / gene_sd
    designs_unique: list of unique reaction design dicts
    index_map     : {unique_idx: orig_idx in pooled list}
    sig_to_genes  : {ko_signature: [list of all gene design dicts]}
    """
    all_rxn  = []
    all_gene = []
    base_sol = None

    for path in pkl_paths:
        print(f"  Loading {path}...")
        with open(path, "rb") as f:
            sol = pickle.load(f)
        if base_sol is None:
            base_sol = sol
        all_rxn.extend(sol.get_reaction_sd())
        all_gene.extend(sol.get_gene_sd())

    print(f"  Total designs across all pkls: {len(all_rxn)}")

    sig_to_rxn   = {}
    sig_to_genes = {}
    index_map    = {}

    for orig_idx, (rxn, gene) in enumerate(zip(all_rxn, all_gene)):
        sig = ko_signature(rxn)
        if sig not in sig_to_rxn:
            sig_to_rxn[sig]   = rxn
            sig_to_genes[sig] = []
            index_map[len(sig_to_rxn) - 1] = orig_idx
        sig_to_genes[sig].append(gene)

    designs_unique = list(sig_to_rxn.values())
    genes_unique   = [sig_to_genes[ko_signature(d)][0]
                      for d in designs_unique]

    n_total_gene = sum(len(v) for v in sig_to_genes.values())
    print(f"  Unique reaction designs: {len(designs_unique)}")
    print(f"  Total gene designs preserved: {n_total_gene}")
    print(f"  Mean gene designs per reaction design: "
          f"{n_total_gene / len(designs_unique):.2f}")

    combined             = copy.deepcopy(base_sol)
    combined.reaction_sd = designs_unique
    combined.gene_sd     = genes_unique

    return combined, designs_unique, index_map, sig_to_genes


def build_design_table(designs_unique, index_map, sig_to_genes):
    """
    Build one-row-per-reaction-design DataFrame with gene design info.
    """
    rows = []
    for unique_idx, design in enumerate(designs_unique):
        sig = ko_signature(design)
        kos = sorted([rid for rid, v in design.items()
                      if v is not None and v < 0])
        kis = sorted([rid for rid, v in design.items()
                      if v is not None and v > 0])

        gene_designs_for_sig = sig_to_genes.get(sig, [])
        gene_strs = [
            "{" + ";".join(sorted([
                gid for gid, v in gd.items()
                if v is not None and v < 0
            ])) + "}"
            for gd in gene_designs_for_sig
        ]

        rows.append({
            "reaction_design_index": unique_idx,
            "original_index":        index_map[unique_idx],
            "n_reaction_kos":        len(kos),
            "n_kis":                 len(kis),
            "n_interventions":       len(kos) + len(kis),
            "reaction_kos":          ";".join(kos),
            "reaction_kis":          ";".join(kis),
            "n_gene_designs":        len(gene_designs_for_sig),
            "gene_designs":          ", ".join(gene_strs),
        })

    return (pd.DataFrame(rows)
            .sort_values("reaction_design_index")
            .reset_index(drop=True))


def process_condition(pkl_paths, label, out_dir, lex_csv=None):
    """
    Full pipeline for one condition:
    load → deduplicate → save combined pkl → save design table TSV.
    Optionally merges balance score from lex summary CSV.

    Returns designs_unique, index_map, sig_to_genes.
    """
    os.makedirs(out_dir, exist_ok=True)

    combined, designs_unique, index_map, sig_to_genes = \
        load_and_deduplicate(pkl_paths)

    # save combined pkl
    combined_path = os.path.join(out_dir,
                                 f"combined_solutions_{label}.pkl")
    with open(combined_path, "wb") as f:
        pickle.dump(combined, f)
    print(f"  Saved: {combined_path}")

    # build design table
    df_table = build_design_table(designs_unique, index_map, sig_to_genes)

    # optionally merge balance score
    if lex_csv and os.path.exists(lex_csv):
        df_lex   = pd.read_csv(lex_csv)
        df_table = df_table.merge(
            df_lex[["design_index", "balance_score_min"]].rename(
                columns={"design_index": "reaction_design_index"}),
            on="reaction_design_index", how="left"
        )
        print(f"  Merged balance scores from {lex_csv}")

    tsv_path = os.path.join(out_dir, f"design_table_{label}.tsv")
    df_table.to_csv(tsv_path, sep="\t", index=False)
    print(f"  Saved: {tsv_path}")

    return designs_unique, index_map, sig_to_genes


# ── standalone entry point ────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Process SD pkl output(s) into combined pkl + TSV table.")
    parser.add_argument("--aerobic",   nargs="+", required=True,
                        help="One or more aerobic SD pkl files")
    parser.add_argument("--anaerobic", nargs="+", required=True,
                        help="One or more anaerobic SD pkl files")
    parser.add_argument("--out",       default="results/",
                        help="Output directory (default: results/)")
    parser.add_argument("--lex-aero",  default=None,
                        help="Optional: lex_summary_aerobic.csv to merge scores")
    parser.add_argument("--lex-ana",   default=None,
                        help="Optional: lex_summary_anaerobic.csv to merge scores")
    args = parser.parse_args()

    print("── Aerobic ──")
    process_condition(args.aerobic,   "aerobic",
                      args.out, args.lex_aero)

    print("\n── Anaerobic ──")
    process_condition(args.anaerobic, "anaerobic",
                      args.out, args.lex_ana)

    print("\nDone.")