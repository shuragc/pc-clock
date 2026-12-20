#!/usr/bin/env python3
"""WP5: Precision Therapeutic Vulnerability Mapping in Human MM Cell Lines (DepMap_26Q1 + CCLE + GDSC_Release8.5).

Uses the FROZEN PC-Clock model (ZERO refitting) to score all Multiple Myeloma cell lines with RNA-seq
and test correlations with CRISPR gene dependencies (MCL1, BCL2, BCL2L1, IRF4, PRDM1, XBP1, proteasome, DDR/CDK4/6)
and GDSC1/GDSC2 drug sensitivity (Venetoclax, Navitoclax, Bortezomib, Carfilzomib, Palbociclib, ATR/WEE1/AURKA inhibitors).
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pcclock.model import PCClockModel, PCClockParams
from pcclock.paths import get_omics_root

OMICS_ROOT = get_omics_root()
RES_DIR = PROJECT_ROOT / "results"


def main():
    params = PCClockParams.load(RES_DIR / "pcclock_params_v1.json")
    model = PCClockModel(params)

    print("=== 1. Loading DepMap_26Q1 MM Cell Line Metadata & CCLE RNA-seq ===", flush=True)
    mod = pd.read_csv(OMICS_ROOT / "DepMap_26Q1" / "Model.csv")
    mm_mask = mod["OncotreeSubtype"].astype(str).str.contains("Myeloma|Plasma Cell", case=False, na=False)
    mm_mod = mod[mm_mask].copy()
    print(f"  DepMap MM models: {len(mm_mod)}", flush=True)

    # Load CCLE RNA-seq TPM (genes x cell lines)
    ccle_path = OMICS_ROOT / "CCLE_DepMap" / "测序数据" / "CCLE_RNAseq_rsem_genes_tpm_20180929.txt.gz"
    ccle = pd.read_csv(ccle_path, sep="\t")
    # Columns: gene_id, transcript_ids, CELL_LINE_TISSUE ...
    # Map gene_id (Ensembl) -> symbol via GRCh38 annotation
    from pcclock.io_utils import load_grch38_gene_annotations
    ann = load_grch38_gene_annotations().drop_duplicates("ensembl_id")
    ens2sym = dict(zip(ann["ensembl_id"], ann["hgnc_symbol"]))
    ccle["symbol"] = ccle["gene_id"].astype(str).str.split(".").str[0].map(ens2sym)
    ccle = ccle.dropna(subset=["symbol"])

    # Match CCLE column names to MM cell line stripped names
    mm_names = set(mm_mod["StrippedCellLineName"].astype(str).str.upper())
    ccle_cols = [c for c in ccle.columns[2:-1] if c.split("_")[0].upper() in mm_names]
    print(f"  Matched CCLE RNA-seq MM cell lines: {len(ccle_cols)}", flush=True)
    mat = ccle[["symbol"] + ccle_cols].groupby("symbol").sum()
    mat_log = pd.DataFrame(np.log2(np.clip(mat.to_numpy(dtype=np.float64), 0, None) + 1.0), index=mat.index, columns=[c.split("_")[0].upper() for c in mat.columns])
    # Deduplicate if any stripped name repeats
    mat_log = mat_log.T.groupby(level=0).mean().T

    scores = model.score(mat_log, include_benchmarks=True)
    # Attach ModelID
    name2id = dict(zip(mm_mod["StrippedCellLineName"].astype(str).str.upper(), mm_mod["ModelID"]))
    scores["ModelID"] = scores.index.map(name2id)
    scores.to_csv(RES_DIR / "depmap_mm_celllines_pcclock.csv")
    print(f"  Scored {len(scores)} MM cell lines | PC_Longevity range=[{scores['PC_Longevity'].min():.2f}, {scores['PC_Longevity'].max():.2f}]")

    # 2. CRISPR Gene Dependencies (DepMap 26Q1)
    print("\n=== 2. Testing CRISPR Gene Dependencies (DepMap 26Q1) ===", flush=True)
    crispr_path = OMICS_ROOT / "DepMap_26Q1" / "CRISPRGeneEffect_26Q1.csv"
    # Read header first to only load relevant columns + ModelID!
    with open(crispr_path, "r", encoding="utf-8") as fh:
        hdr = [h.strip().strip('"') for h in fh.readline().strip().split(",")]
    target_genes = [
        "MCL1", "BCL2", "BCL2L1", "IRF4", "PRDM1", "XBP1", "ERN1", "ZBTB20", "TNFRSF17", "SDC1",
        "PSMB5", "PSMD4", "PSMC2", "VCP", "MYC", "CCND1", "CCND2", "CDK4", "CDK6", "RB1",
        "CDKN2C", "TP53", "MDM2", "ATR", "CHEK1", "WEE1", "AURKA", "AURKB", "PLK1", "BIRC5",
        "BCL2A1", "IKZF1", "IKZF3", "CRBN", "PIM2", "BHLHA15", "HSPA5", "EIF2AK3", "ATG5",
    ]
    col_indices = [0]
    col_map = {}
    for idx, c in enumerate(hdr[1:], start=1):
        sym = c.split(" ")[0].strip('"')
        if sym in target_genes:
            col_indices.append(idx)
            col_map[c] = sym
    crispr = pd.read_csv(crispr_path, usecols=col_indices, index_col=0)
    crispr.index.name = "ModelID"
    crispr = crispr.rename(columns=col_map)

    mm_ids = [m for m in scores["ModelID"].dropna().unique() if m in crispr.index]
    sc_by_id = scores.dropna(subset=["ModelID"]).drop_duplicates("ModelID").set_index("ModelID").loc[mm_ids]
    cr_mm = crispr.loc[mm_ids]
    print(f"  Matched MM cell lines with CRISPR + RNA-seq: n={len(mm_ids)}", flush=True)

    dep_rows = []
    for g in sorted(col_map.values()):
        if g not in cr_mm.columns:
            continue
        gv = cr_mm[g]
        mean_eff = float(gv.mean())
        for ax in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Path_UPR"]:
            valid = gv.notna() & sc_by_id[ax].notna()
            if valid.sum() >= 8:
                rho, pv = spearmanr(sc_by_id.loc[valid, ax], gv[valid])
                dep_rows.append({
                    "gene": g, "axis": ax, "n": int(valid.sum()),
                    "mean_CRISPR_effect": round(mean_eff, 4),
                    "rho": round(float(rho), 4), "p": float(pv),
                })
    df_dep = pd.DataFrame(dep_rows)
    df_dep.to_csv(RES_DIR / "table_depmap_crispr_pcclock_correlations.csv", index=False)
    print("  Top CRISPR dependencies correlated with PC-Clock axes (p < 0.10):")
    print(df_dep[df_dep["p"] < 0.10].sort_values("p").head(25).to_string(index=False))

    # 3. GDSC2 Drug Sensitivity (DepMap GDSC2_AUC_Matrix.csv + GDSC_Release8.5)
    print("\n=== 3. Testing Drug Sensitivity (GDSC2 AUC & GDSC1/2 Dose Response) ===", flush=True)
    gdsc_auc = pd.read_csv(OMICS_ROOT / "DepMap_26Q1" / "GDSC2_AUC_Matrix.csv", index_col=0)
    # Check orientation: rows=ModelID or cols=ModelID?
    if any(str(i).startswith("ACH-") for i in gdsc_auc.index[:10]):
        drug_df = gdsc_auc
    else:
        drug_df = gdsc_auc.T
    mm_drug_ids = [m for m in scores["ModelID"].dropna().unique() if m in drug_df.index]
    print(f"  Matched MM cell lines in GDSC2_AUC_Matrix: n={len(mm_drug_ids)}, n_drugs={drug_df.shape[1]}", flush=True)
    drug_rows = []
    if len(mm_drug_ids) >= 8:
        sc_d = scores.dropna(subset=["ModelID"]).drop_duplicates("ModelID").set_index("ModelID").loc[mm_drug_ids]
        sub_d = drug_df.loc[mm_drug_ids]
        for drug in sub_d.columns:
            dv = pd.to_numeric(sub_d[drug], errors="coerce")
            if dv.notna().sum() < 8:
                continue
            for ax in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI"]:
                valid = dv.notna() & sc_d[ax].notna()
                if valid.sum() >= 8:
                    rho, pv = spearmanr(sc_d.loc[valid, ax], dv[valid])
                    if np.isfinite(rho):
                        drug_rows.append({
                            "drug": drug, "axis": ax, "n": int(valid.sum()),
                            "mean_AUC": round(float(dv.mean()), 4),
                            "rho": round(float(rho), 4), "p": float(pv),
                        })
        df_drug = pd.DataFrame(drug_rows)
        df_drug.to_csv(RES_DIR / "table_gdsc2_drug_pcclock_correlations.csv", index=False)
        print("  Top GDSC2 drugs correlated with PC_Longevity / PC_Escape / SEI (p < 0.05):")
        print(df_drug[df_drug["p"] < 0.05].sort_values("p").head(30).to_string(index=False))

        # Specifically highlight canonical MM / senolytic / DDR drugs
        key_drugs = ["VENETOCLAX", "NAVITOCLAX", "BORTEZOMIB", "MG-132", "PALBOCICLIB", "RIBOCICLIB", "ABEMACICLIB", "ALISERTIB", "WEE1", "MK-1775", "AZD6738", "VE-822", "OLAPARIB", "TALAZOPARIB", "LENALIDOMIDE", "VORINOSTAT", "PANOBINOSTAT", "DASATINIB", "DINACICLIB", "AZD5991", "MIM1", "UMI-77", "WEHI-539", "SABUTOCLAX"]
        hit_k = df_drug[df_drug["drug"].astype(str).str.upper().apply(lambda x: any(k in x for k in key_drugs))]
        if len(hit_k):
            print("\n  Key MM / Senolytic / DDR Drugs in GDSC2:")
            print(hit_k[hit_k["axis"].isin(["PC_Longevity", "PC_Escape", "SEI"])].sort_values("p").head(25).to_string(index=False))

    print("\nDONE 06_wp5_drug_depmap_gdsc.py", flush=True)


if __name__ == "__main__":
    main()
