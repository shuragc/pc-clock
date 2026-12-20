#!/usr/bin/env python3
"""WP1 Layer 2 & 3: BCR Isotype/CSR Contrast (IgM vs IgG/IgA), mtDNA transcriptional proxy,
and GSE293872 Healthy Adult (HA1-HA3) vs AL Amyloidosis (AL1-AL5) 10x single-cell validation.
"""
import gzip
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import spearmanr, mannwhitneyu, kruskal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pcclock.model import PCClockModel, PCClockParams
from pcclock.paths import get_omics_root, get_pool_root
from pcclock.io_utils import log2_cpm, compute_transcriptional_entropy

OMICS_ROOT = get_omics_root()
RES_DIR = PROJECT_ROOT / "results"


def run_bcr_isotype_and_mtdna_analysis():
    print("=== 1. BCR Isotype / CSR Contrast on GSE175384 Normal PB/CircPC & GSE118900 ===", flush=True)
    df175 = pd.read_csv(RES_DIR / "gse175384_pcclock_scores.csv", index_col=0)
    # Extract IgM vs IgG vs IgA in normal PB and Circulating PCs
    iso_sub = df175[df175["Sample_title"].str.contains("IgM|IgG|IgA", case=False, na=False)].copy()
    iso_sub["isotype"] = iso_sub["Sample_title"].str.extract(r"(IgM|IgG|IgA)", expand=False)
    iso_sub["csr_switched"] = iso_sub["isotype"].isin(["IgG", "IgA"]).astype(int)
    print("  [GSE175384 Normal PB/CircPC by Isotype (Pre-CSR IgM vs Post-CSR IgG/IgA)]:")
    print(iso_sub.groupby(["stage_label", "isotype"])[["PC_Longevity", "PC_SenBarrier", "PC_Escape", "glti_rho"]].mean().round(4).to_string())
    iso_sub.to_csv(RES_DIR / "table_gse175384_isotype_csr.csv")

    # GSE230705 MT transcript fraction across popA -> popB -> popD
    pb230 = pd.read_csv(RES_DIR / "gse230705_pseudobulk_pcclock_scores.csv")
    print("\n  [GSE230705 Normal BM Plasma Cell MT Transcript % & Aging Proxies (popA -> popB -> popD)]:")
    print(pb230.groupby("pop_label")[["PC_Longevity", "PC_SenBarrier", "median_mt_pct", "glti_rho", "tx_entropy"]].mean().round(4).to_string())

    # GSE293872 Healthy Adult (HA1-HA3) vs AL Amyloidosis (AL1-AL5) BM B-lineage 10x scRNA-seq
    print("\n=== 2. Scoring GSE293872 (Healthy Adult HA1-3 vs AL1-5 BM Plasma Cells, 10x scRNA-seq) ===", flush=True)
    params = PCClockParams.load(RES_DIR / "pcclock_params_v1.json")
    model = PCClockModel(params)
    p293 = OMICS_ROOT / "GSE293872" / "测序数据"
    mtx_files = sorted(p293.glob("*_gex_matrix.mtx.gz"))
    pb_pc_cols = {}
    pb_b_cols = {}
    meta_rows = []
    for mf in mtx_files:
        prefix = mf.name.replace("_matrix.mtx.gz", "")
        samp = prefix.split("_")[1]  # AL1..AL5, HA1..HA3
        cond = "Healthy_Adult" if samp.startswith("HA") else "AL_Amyloidosis"
        bf = p293 / f"{prefix}_barcodes.tsv.gz"
        ff = p293 / f"{prefix}_features.tsv.gz"
        if not (bf.exists() and ff.exists()):
            continue
        with gzip.open(ff, "rt", encoding="utf-8", errors="replace") as fh:
            genes = [l.strip().split("\t")[1] if "\t" in l else l.strip() for l in fh]
        with gzip.open(mf, "rb") as fh:
            mat = mmread(fh).tocsc()
        # Identify Plasma Cells (SDC1/MZB1/XBP1/JCHAIN high, MS4A1 low) vs Mature B cells (MS4A1/CD79A high, SDC1 low)
        g_idx = {g: i for i, g in enumerate(genes)}
        tot = np.asarray(mat.sum(axis=0)).ravel()
        pc_markers = [g_idx[g] for g in ["SDC1", "MZB1", "XBP1", "JCHAIN", "PRDM1", "TNFRSF17"] if g in g_idx]
        b_markers = [g_idx[g] for g in ["MS4A1", "CD79A", "CD79B", "CD19", "PAX5"] if g in g_idx]
        mt_idx = [i for i, g in enumerate(genes) if g.startswith("MT-")]
        pc_umi = np.asarray(mat[pc_markers, :].sum(axis=0)).ravel() if pc_markers else np.zeros(mat.shape[1])
        b_umi = np.asarray(mat[b_markers, :].sum(axis=0)).ravel() if b_markers else np.zeros(mat.shape[1])
        mt_pct = np.asarray(mat[mt_idx, :].sum(axis=0)).ravel() / np.maximum(tot, 1.0) if mt_idx else np.zeros(mat.shape[1])

        qc = (tot >= 500) & (mt_pct < 0.25)
        is_pc = qc & (pc_umi >= 10) & (pc_umi > b_umi * 2.0)
        is_b = qc & (b_umi >= 5) & (pc_umi < 5)
        if is_pc.sum() >= 20:
            s_pc = pd.Series(np.asarray(mat[:, is_pc].sum(axis=1)).ravel(), index=genes).groupby(level=0).sum()
            pb_pc_cols[f"{samp}_PC"] = s_pc
            meta_rows.append({"sample_key": f"{samp}_PC", "donor": samp, "condition": cond, "lineage": "Plasma_Cell", "n_cells": int(is_pc.sum()), "median_mt_pct": float(np.median(mt_pct[is_pc]))})
        if is_b.sum() >= 20:
            s_b = pd.Series(np.asarray(mat[:, is_b].sum(axis=1)).ravel(), index=genes).groupby(level=0).sum()
            pb_b_cols[f"{samp}_B"] = s_b
            meta_rows.append({"sample_key": f"{samp}_B", "donor": samp, "condition": cond, "lineage": "B_Cell", "n_cells": int(is_b.sum()), "median_mt_pct": float(np.median(mt_pct[is_b]))})

    all_pb = pd.DataFrame({**pb_pc_cols, **pb_b_cols}).fillna(0.0)
    all_log = log2_cpm(all_pb)
    sc293 = model.score(all_log, include_benchmarks=True)
    meta293 = pd.DataFrame(meta_rows).set_index("sample_key").join(sc293)
    meta293.to_csv(RES_DIR / "gse293872_bm_lineage_pcclock.csv")
    print(meta293[["donor", "condition", "lineage", "n_cells", "PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "median_mt_pct"]].round(3).to_string())


if __name__ == "__main__":
    run_bcr_isotype_and_mtdna_analysis()
    print("\nDONE 04c_bcr_isotype_and_gse293872.py", flush=True)
