#!/usr/bin/env python3
"""Fix symbol parsing for GSE118900 (SYMBOL|chr|pos) and patient mapping for GSE117156 (via GSE117156_metadata.txt.gz),
plus score GSE293872 (Healthy adult vs AL amyloidosis 10x scRNA-seq)."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import spearmanr, mannwhitneyu, kruskal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pcclock.model import PCClockModel, PCClockParams
from pcclock.paths import get_omics_root, get_pool_root
from pcclock.io_utils import log2_cpm, compute_gene_length_imbalance, compute_transcriptional_entropy

OMICS_ROOT = get_omics_root()
RES_DIR = PROJECT_ROOT / "results"


def run_gse118900_fixed(model: PCClockModel):
    print("=== 1. GSE118900 Fixed (Mayo Smart-seq2, 597 cells: IgM-MGUS/MGUS/SMM/NDMM/RRMM) ===", flush=True)
    tpm = pd.read_csv(OMICS_ROOT / "GSE118900" / "测序数据" / "GSE118900_MM.scrna-seq.tpm.pass.txt.gz", sep="\t", index_col=0)
    # Strip |chr|pos -> clean HGNC gene symbol!
    tpm.index = tpm.index.astype(str).str.split("|").str[0]
    tpm = tpm.groupby(level=0).mean()
    expr = pd.DataFrame(np.log2(np.clip(tpm.to_numpy(dtype=np.float64), 0, None) + 1.0), index=tpm.index, columns=tpm.columns)

    meta_rows = []
    for col in expr.columns:
        st = "Other"
        for tag in ["IgM-MGUS", "MGUS", "SMM", "NDMM", "RRMM"]:
            if col.startswith(tag):
                st = tag
                break
        meta_rows.append({"cell_id": col, "stage": st, "patient": col.split("_")[0]})
    meta = pd.DataFrame(meta_rows).set_index("cell_id")

    scores = model.score(expr, include_benchmarks=True)
    scores["glti_rho"] = compute_gene_length_imbalance(expr)
    scores["tx_entropy"] = compute_transcriptional_entropy(expr, top_n=1500)
    full = meta.join(scores)
    full.to_csv(RES_DIR / "gse118900_smartseq2_pcclock.csv")

    order = ["IgM-MGUS", "MGUS", "SMM", "NDMM", "RRMM"]
    print("  Cell-level means across stages (n=597):")
    print(full.groupby("stage")[["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Bench_SenMayo", "glti_rho", "tx_entropy"]].mean().reindex(order).round(4).to_string())
    print("\n  Patient-level pseudobulk means (n_patients=", full["patient"].nunique(), "):")
    pt = full.groupby(["patient", "stage"])[["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI"]].mean().reset_index()
    pt.to_csv(RES_DIR / "gse118900_patient_pcclock.csv", index=False)
    print(pt.groupby("stage")[["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI"]].mean().reindex(order).round(4).to_string())

    # Compare IgM-MGUS vs IgG/IgA MGUS & NDMM/RRMM
    sub_igm = full[full["stage"] == "IgM-MGUS"]
    sub_nd = full[full["stage"].isin(["NDMM", "RRMM"])]
    for col in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI"]:
        u, pv = mannwhitneyu(sub_nd[col].dropna(), sub_igm[col].dropna())
        print(f"    NDMM/RRMM vs IgM-MGUS | {col:14s}: {sub_igm[col].mean():+.3f} -> {sub_nd[col].mean():+.3f} (p={pv:.2e})")


def run_gse117156_fixed(model: PCClockModel):
    print("\n=== 2. GSE117156 Fixed (Ledergor MARS-seq 40 patients via Amp_batch_ID -> Experiment_ID) ===", flush=True)
    meta_c = pd.read_csv(OMICS_ROOT / "GSE117156" / "非测序数据" / "GSE117156_metadata.txt.gz", sep="\t")
    ab2exp = meta_c.dropna(subset=["Amp_batch_ID", "Experiment_ID"]).drop_duplicates("Amp_batch_ID").set_index("Amp_batch_ID")["Experiment_ID"].to_dict()
    print(f"  Mapped {len(ab2exp)} Amp_batch_IDs -> {len(set(ab2exp.values()))} unique patients/experiments", flush=True)

    xl = pd.ExcelFile(OMICS_ROOT / "GSE117156" / "非测序数据" / "supplementary_tables.xlsx")
    t1 = xl.parse("Supplementary Table 1", header=3).dropna(subset=["Unnamed: 0"]) if "Unnamed: 0" in xl.parse("Supplementary Table 1", header=3).columns else xl.parse("Supplementary Table 1", header=3)
    # Inspect column 0 cleanly
    t1_raw = xl.parse("Supplementary Table 1", header=2)
    hdr_row = t1_raw.iloc[0].tolist()
    t1 = t1_raw.iloc[1:].copy()
    t1.columns = [str(x) if pd.notna(x) else f"col_{i}" for i, x in enumerate(hdr_row)]
    t1 = t1.dropna(subset=[t1.columns[0]])
    c_pt = t1.columns[0]
    meta_map = t1.set_index(c_pt).to_dict("index")

    seq_dir = OMICS_ROOT / "GSE117156" / "测序数据"
    plate_files = sorted(seq_dir.glob("GSM*.txt.gz"))
    pt_sums, pt_cells = {}, {}
    for pf in plate_files:
        # Filename: GSM3272359_AB2136.txt.gz -> AB2136 -> Experiment_ID e.g. 'MARSseq_hip01_BMPC#1' -> patient 'hip01'
        ab_id = pf.name.replace(".txt.gz", "").split("_", 1)[1]
        raw_exp = str(ab2exp.get(ab_id, ab_id))
        toks = raw_exp.split("_")
        exp_id = toks[1] if len(toks) >= 2 else raw_exp
        try:
            mat = pd.read_csv(pf, sep="\t", index_col=0)
        except Exception:
            continue
        keep_c = mat.sum(axis=0) >= 300
        if keep_c.sum() == 0:
            continue
        s = mat.loc[:, keep_c].sum(axis=1)
        if exp_id not in pt_sums:
            pt_sums[exp_id] = s
            pt_cells[exp_id] = int(keep_c.sum())
        else:
            pt_sums[exp_id] = pt_sums[exp_id].add(s, fill_value=0.0)
            pt_cells[exp_id] += int(keep_c.sum())

    pb = pd.DataFrame(pt_sums).fillna(0.0)
    pb = pb[~pb.index.astype(str).str.startswith("ERCC-")]
    pb_log = log2_cpm(pb)
    scores = model.score(pb_log, include_benchmarks=True)
    scores["n_cells"] = [pt_cells[p] for p in scores.index]

    def parse_diag(pid):
        p = str(pid)
        if p in meta_map and "diagnosis" in meta_map[p]:
            return str(meta_map[p]["diagnosis"])
        up = p.upper()
        if up.startswith("HIP") or up.startswith("CTRL") or "NORM" in up: return "Healthy_Control"
        if up.startswith("MGUS"): return "MGUS"
        if up.startswith("SMM"): return "SMM"
        if up.startswith("AL"): return "AL"
        if up.startswith("MM") or up.startswith("NDMM"): return "NDMM"
        if up.startswith("RR") or up.startswith("REL"): return "RRMM"
        return "Other"

    scores["diagnosis"] = [parse_diag(p) for p in scores.index]
    scores["age"] = [pd.to_numeric(meta_map.get(p, {}).get("Age", np.nan), errors="coerce") for p in scores.index]
    scores["ifish"] = [str(meta_map.get(p, {}).get("iFISH", "")) for p in scores.index]
    scores.to_csv(RES_DIR / "gse117156_patient_pcclock.csv")
    print(f"  GSE117156 patients aggregated: {len(scores)} | counts={scores['diagnosis'].value_counts().to_dict()}")
    print(scores.groupby("diagnosis")[["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Bench_SenMayo", "age"]].mean().round(4).to_string())
    # Age independence check in Ledergor cohort
    va = scores.dropna(subset=["age"])
    if len(va) >= 10:
        r_al, p_al = spearmanr(va["age"], va["PC_Longevity"])
        r_ae, p_ae = spearmanr(va["age"], va["PC_Escape"])
        print(f"  GSE117156 Age independence (n={len(va)}): r(age,Long)={r_al:+.3f}(p={p_al:.3f}), r(age,Esc)={r_ae:+.3f}(p={p_ae:.3f})")


def main():
    params = PCClockParams.load(RES_DIR / "pcclock_params_v1.json")
    model = PCClockModel(params)
    run_gse118900_fixed(model)
    run_gse117156_fixed(model)
    print("\nDONE 04b_fix_gse118900_and_gse117156.py", flush=True)


if __name__ == "__main__":
    main()
