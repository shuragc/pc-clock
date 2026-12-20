#!/usr/bin/env python3
"""WP2 / WP3 Single-Cell Precursor-to-MM Evolution, Clonal vs Polyclonal Control, and RNA Clock Proxies.

Applies the FROZEN PC-Clock model (results/pcclock_params_v1.json, ZERO refitting) to:
  1. GSE193531 (Boiarsky Nat Commun 2022): 35 donors / 29,387 CD138+ plasma cells across
     NBM -> MGUS -> Low-risk SMM (SMMl) -> High-risk SMM (SMMh) -> NDMM, INCLUDING
     within-patient IG-clonality separation (clonal malignant PCs vs residual polyclonal normal PCs!).
  2. GSE118900 (Mayo Smart-seq2): 597 full-length single plasma cells across MGUS / IgM-MGUS / SMM / NDMM / RRMM
     (including gene-length imbalance & full-length transcriptional entropy).
  3. GSE293872 (10x BM B-lineage): Healthy adult (HA1-HA3) vs AL amyloidosis (AL1-AL5) plasma cell trajectory.
  4. GSE117156 (Ledergor Nat Med 2018): 40-patient MARS-seq precursor-to-MM cohort with age & iFISH metadata.
"""
import gzip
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
from pcclock.io_utils import (
    log2_cpm,
    compute_gene_length_imbalance,
    compute_transcriptional_entropy,
)

OMICS_ROOT = get_omics_root()
POOL_ROOT = get_pool_root()
RES_DIR = PROJECT_ROOT / "results"


def infer_light_chain_clonality(expr_mat: pd.DataFrame, sample_ids: pd.Series, stage_ids: pd.Series) -> pd.Series:
    """Separate clonal malignant PCs from residual normal polyclonal PCs within MGUS/SMM/MM patients
    using single-cell IGKC vs IGLC (kappa/lambda) light-chain restriction (Boiarsky / Ledergor approach).
    """
    has_k = "IGKC" in expr_mat.index
    lam_genes = [g for g in ["IGLC1", "IGLC2", "IGLC3", "IGLC6", "IGLC7"] if g in expr_mat.index]
    if not has_k or not lam_genes:
        return pd.Series("Unknown", index=expr_mat.columns)

    k_val = expr_mat.loc["IGKC"].to_numpy(dtype=np.float64)
    l_val = expr_mat.loc[lam_genes].sum(axis=0).to_numpy(dtype=np.float64)
    ratio = np.log2((k_val + 1.0) / (l_val + 1.0))  # > +1 -> Kappa, < -1 -> Lambda
    cell_lc = pd.Series(np.where(ratio > 1.0, "Kappa", np.where(ratio < -1.0, "Lambda", "Ambiguous")), index=expr_mat.columns)

    clonality = pd.Series("Normal_Donor_PC", index=expr_mat.columns)
    for sid in sample_ids.unique():
        mask = sample_ids == sid
        stg = stage_ids.loc[mask].iloc[0]
        if stg == "NBM":
            clonality.loc[mask] = "Healthy_NBM_PC"
            continue
        sub_lc = cell_lc.loc[mask]
        nk = (sub_lc == "Kappa").sum()
        nl = (sub_lc == "Lambda").sum()
        if nk + nl < 10:
            clonality.loc[mask] = "Undetermined"
            continue
        dom = "Kappa" if nk >= nl else "Lambda"
        frac_dom = max(nk, nl) / (nk + nl)
        if frac_dom < 0.65:
            # Very polyclonal MGUS sample: mark dominant vs minority cautiously
            clonality.loc[mask] = np.where(sub_lc == dom, "Major_LightChain", "Minor_Polyclonal_PC")
        else:
            clonality.loc[mask] = np.where(
                sub_lc == dom, "Clonal_Malignant_PC",
                np.where(sub_lc == "Ambiguous", "Ambiguous", "Residual_Normal_PC")
            )
    return clonality


def run_gse193531(model: PCClockModel):
    print("\n=== 1. Scoring GSE193531 (Boiarsky 35 donors / 29,387 cells: NBM->MGUS->SMMl->SMMh->NDMM) ===", flush=True)
    csv_gz = OMICS_ROOT / "GSE193531" / "测序数据" / "GSE193531_umi-count-matrix.csv.gz"
    df = pd.read_csv(csv_gz, index_col=0)
    print(f"  Loaded UMI matrix: {df.shape}", flush=True)

    # Parse sample & stage from barcode suffixes (e.g., AAAC...-1-MM-5.138P)
    barcodes = df.columns.astype(str)
    sample_id = pd.Series(["-".join(b.split("-")[2:]) for b in barcodes], index=barcodes)

    def map_stage(s):
        if s.startswith("NBM"):
            return 0, "NBM"
        if s.startswith("MGUS"):
            return 1, "MGUS"
        if s.startswith("SMMl"):
            return 2, "SMM_LowRisk"
        if s.startswith("SMMh"):
            return 3, "SMM_HighRisk"
        if s.startswith("MM"):
            return 4, "NDMM"
        return -1, "Other"

    st_parsed = sample_id.map(map_stage)
    stage_num = pd.Series([x[0] for x in st_parsed], index=barcodes)
    stage_lbl = pd.Series([x[1] for x in st_parsed], index=barcodes)

    # Basic QC
    tot_umi = df.sum(axis=0)
    n_genes = (df > 0).sum(axis=0)
    keep = (tot_umi >= 500) & (n_genes >= 300)
    df = df.loc[:, keep]
    sample_id = sample_id.loc[keep]
    stage_num = stage_num.loc[keep]
    stage_lbl = stage_lbl.loc[keep]
    print(f"  After QC: {df.shape[1]} cells across {sample_id.nunique()} patients", flush=True)

    # 1A. Patient-level pseudobulk (all cells AND clonal-only vs residual-normal-only!)
    clonality = infer_light_chain_clonality(df, sample_id, stage_lbl)
    print("  Clonality breakdown:\n", clonality.value_counts().to_string(), flush=True)

    # Pseudobulk per patient (using clonal cells for MGUS/SMM/MM when available >=20 cells, else all cells)
    pb_all_cols = {}
    pb_clonal_cols = {}
    pb_resnorm_cols = {}
    pb_meta = []
    for sid in sorted(sample_id.unique()):
        m = sample_id == sid
        stg_n = int(stage_num.loc[m].iloc[0])
        stg_l = str(stage_lbl.loc[m].iloc[0])
        pb_all_cols[sid] = df.loc[:, m].sum(axis=1)
        m_cl = m & clonality.isin(["Healthy_NBM_PC", "Clonal_Malignant_PC", "Major_LightChain"])
        m_rn = m & (clonality == "Residual_Normal_PC")
        if m_cl.sum() >= 15:
            pb_clonal_cols[sid] = df.loc[:, m_cl].sum(axis=1)
        else:
            pb_clonal_cols[sid] = df.loc[:, m].sum(axis=1)
        if m_rn.sum() >= 15:
            pb_resnorm_cols[sid] = df.loc[:, m_rn].sum(axis=1)
        pb_meta.append({
            "sample_id": sid,
            "stage_num": stg_n,
            "stage_label": stg_l,
            "n_cells_total": int(m.sum()),
            "n_cells_clonal": int(m_cl.sum()),
            "n_cells_residual_normal": int(m_rn.sum()),
        })

    pb_meta_df = pd.DataFrame(pb_meta).set_index("sample_id")
    pb_clonal_log = log2_cpm(pd.DataFrame(pb_clonal_cols))
    pb_scores = model.score(pb_clonal_log, include_benchmarks=True)
    pb_scores["glti_rho"] = compute_gene_length_imbalance(pb_clonal_log)
    pb_scores["tx_entropy"] = compute_transcriptional_entropy(pb_clonal_log)
    pb_full = pb_meta_df.join(pb_scores)
    pb_full.to_csv(RES_DIR / "gse193531_patient_clonal_pcclock.csv")

    print("\n  --- GSE193531 Patient-Level Clonal PC-Clock Across NBM -> MGUS -> SMMl -> SMMh -> NDMM ---")
    cols_show = ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Bench_SenMayo", "Bench_GEP70", "glti_rho", "tx_entropy"]
    print(pb_full.groupby("stage_label")[cols_show].mean().loc[["NBM", "MGUS", "SMM_LowRisk", "SMM_HighRisk", "NDMM"]].round(4).to_string())

    # Paired Clonal vs Residual Normal PC control within the same patients (Ablation Control #2!)
    if len(pb_resnorm_cols) >= 4:
        common_pts = sorted(pb_resnorm_cols.keys())
        rn_log = log2_cpm(pd.DataFrame({k: pb_resnorm_cols[k] for k in common_pts}))
        rn_scores = model.score(rn_log, include_benchmarks=True)
        pair_rows = []
        for pt in common_pts:
            pair_rows.append({
                "patient": pt,
                "stage": pb_meta_df.loc[pt, "stage_label"],
                "n_clonal": pb_meta_df.loc[pt, "n_cells_clonal"],
                "n_resnorm": pb_meta_df.loc[pt, "n_cells_residual_normal"],
                "Clonal_Longevity": pb_full.loc[pt, "PC_Longevity"],
                "ResNorm_Longevity": rn_scores.loc[pt, "PC_Longevity"],
                "Clonal_SenBarrier": pb_full.loc[pt, "PC_SenBarrier"],
                "ResNorm_SenBarrier": rn_scores.loc[pt, "PC_SenBarrier"],
                "Clonal_Escape": pb_full.loc[pt, "PC_Escape"],
                "ResNorm_Escape": rn_scores.loc[pt, "PC_Escape"],
                "Clonal_SEI": pb_full.loc[pt, "SEI"],
                "ResNorm_SEI": rn_scores.loc[pt, "SEI"],
            })
        df_pair = pd.DataFrame(pair_rows)
        df_pair.to_csv(RES_DIR / "gse193531_paired_clonal_vs_residual_normal.csv", index=False)
        print(f"\n  --- Ablation Control #2: Paired Clonal vs Residual Normal PCs (n={len(df_pair)} patients) ---")
        print(df_pair[["patient", "stage", "Clonal_Longevity", "ResNorm_Longevity", "Clonal_SenBarrier", "ResNorm_SenBarrier", "Clonal_Escape", "ResNorm_Escape"]].round(3).to_string(index=False))

    # 1B. Single-cell scoring (subsample up to 400 cells per patient -> ~8,500 cells) for state-fraction evolution
    rng = np.random.default_rng(42)
    keep_cells = []
    for sid in sorted(sample_id.unique()):
        idx = sample_id.index[sample_id == sid].tolist()
        if len(idx) > 400:
            idx = rng.choice(idx, size=400, replace=False).tolist()
        keep_cells.extend(idx)
    sub = df.loc[:, keep_cells]
    # Keep expressed genes (>2% cells) + all signature genes
    p = model.params
    sig_g = set(p.longevity_up + p.longevity_down + p.senbarrier_genes + p.escape_genes)
    expr_g = sub.index[(sub > 0).mean(axis=1) >= 0.02].union(sub.index.intersection(list(sig_g)))
    sub_log = log2_cpm(sub.loc[expr_g])
    sc_scores = model.score(sub_log, include_benchmarks=True)
    sc_scores["sample_id"] = sample_id.loc[keep_cells].values
    sc_scores["stage_num"] = stage_num.loc[keep_cells].values
    sc_scores["stage_label"] = stage_lbl.loc[keep_cells].values
    sc_scores["clonality"] = clonality.loc[keep_cells].values
    sc_scores.to_csv(POOL_ROOT / "gse193531_singlecell_pcclock.csv.gz")

    # Patient-level fraction of 4 PC-Clock states (clonal cells only for disease)
    cl_sc = sc_scores[sc_scores["clonality"].isin(["Healthy_NBM_PC", "Clonal_Malignant_PC", "Major_LightChain"])]
    state_tab = pd.crosstab(cl_sc["stage_label"], cl_sc["PC_State"], normalize="index").reindex(["NBM", "MGUS", "SMM_LowRisk", "SMM_HighRisk", "NDMM"])
    state_tab.to_csv(RES_DIR / "gse193531_singlecell_state_fractions.csv")
    print("\n  --- GSE193531 Single-Cell 4-State Composition by Disease Stage (Clonal Cells) ---")
    print(state_tab.round(4).to_string())


def run_gse118900(model: PCClockModel):
    print("\n=== 2. Scoring GSE118900 (Mayo Full-Length Smart-seq2: MGUS/IgM-MGUS/SMM/NDMM/RRMM, 597 cells) ===", flush=True)
    tpm_path = OMICS_ROOT / "GSE118900" / "测序数据" / "GSE118900_MM.scrna-seq.tpm.pass.txt.gz"
    clin_path = OMICS_ROOT / "GSE118900" / "非测序数据" / "GSE118900_GEO_clinical_table.tsv"
    tpm = pd.read_csv(tpm_path, sep="\t", index_col=0)
    clin = pd.read_csv(clin_path, sep="\t")
    # Match columns to Sample_title
    clin["key"] = clin["Sample_title"].astype(str)
    common = [c for c in tpm.columns if c in set(clin["key"])]
    if len(common) < 50:
        # Try matching prefix
        c2s = {}
        for _, r in clin.iterrows():
            c2s[str(r["Sample_title"]).split()[0]] = (r["char_tumor_stage"], r["char_patient"])
        meta_rows = []
        for col in tpm.columns:
            st, pt = c2s.get(col, ("Unknown", col.split("_")[0]))
            if st == "Unknown":
                # Parse directly from column prefix (e.g., SMM0_..., NDMM3_..., RRMM1_..., MGUS_...)
                for tag in ["IgM-MGUS", "MGUS", "SMM", "NDMM", "RRMM"]:
                    if col.startswith(tag):
                        st = tag
                        break
            meta_rows.append({"cell_id": col, "stage": st, "patient": col.split("_")[0]})
        meta = pd.DataFrame(meta_rows).set_index("cell_id")
    else:
        meta = clin.set_index("key").loc[common, ["char_tumor_stage", "char_patient"]].rename(columns={"char_tumor_stage": "stage", "char_patient": "patient"})
        tpm = tpm[common]

    # Log2(TPM + 1)
    expr = pd.DataFrame(np.log2(np.clip(tpm.to_numpy(dtype=np.float64), 0, None) + 1.0), index=tpm.index, columns=tpm.columns)
    # Remove duplicate gene symbols
    expr = expr.groupby(level=0).mean()
    sc_scores = model.score(expr, include_benchmarks=True)
    sc_scores["glti_rho"] = compute_gene_length_imbalance(expr)
    sc_scores["tx_entropy"] = compute_transcriptional_entropy(expr, top_n=1500)
    full = meta.join(sc_scores)
    full.to_csv(RES_DIR / "gse118900_smartseq2_pcclock.csv")
    print(f"  GSE118900 scored: {full.shape}")
    print(full.groupby("stage")[["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "glti_rho", "tx_entropy"]].mean().round(4).to_string())


def run_gse117156(model: PCClockModel):
    print("\n=== 3. Scoring GSE117156 (Ledergor Nat Med 2018: 40-patient MARS-seq HD/MGUS/SMM/NDMM/RRMM + Age & iFISH) ===", flush=True)
    xl = pd.ExcelFile(OMICS_ROOT / "GSE117156" / "非测序数据" / "supplementary_tables.xlsx")
    t1 = xl.parse("Supplementary Table 1", header=3)
    t1 = t1.dropna(subset=[t1.columns[0]])
    t1 = t1.rename(columns={t1.columns[0]: "patient_code", t1.columns[1]: "diagnosis", t1.columns[3]: "sex", t1.columns[4]: "age", t1.columns[5]: "ifish"})
    meta_map = t1.set_index("patient_code")[["diagnosis", "sex", "age", "ifish"]].to_dict("index")

    # Map GSM file -> patient_code via GSE117156_family.soft
    soft_path = OMICS_ROOT / "GSE117156" / "非测序数据" / "GSE117156_family.soft.gz"
    gsm2patient = {}
    gsm2diag = {}
    with gzip.open(soft_path, "rt", encoding="utf-8", errors="replace") as fh:
        cur_gsm = None
        for line in fh:
            if line.startswith("^SAMPLE = "):
                cur_gsm = line.split("=", 1)[1].strip()
            elif cur_gsm and line.startswith("!Sample_title = "):
                tit = line.split("=", 1)[1].strip()
                # Extract patient code token matching Table 1 or NBM/Hip
                parts = tit.replace("-", "_").split("_")
                gsm2patient[cur_gsm] = tit
            elif cur_gsm and line.startswith("!Sample_characteristics_ch1 = "):
                val = line.split("=", 1)[1].strip()
                if "patient" in val.lower() or "donor" in val.lower() or "subject" in val.lower():
                    gsm2patient[cur_gsm] = val.split(":", 1)[-1].strip()
                elif "diagnosis" in val.lower() or "disease" in val.lower() or "condition" in val.lower() or "group" in val.lower():
                    gsm2diag[cur_gsm] = val.split(":", 1)[-1].strip()

    # Build patient-level pseudobulk across all 135 plate txt.gz files
    seq_dir = OMICS_ROOT / "GSE117156" / "测序数据"
    plate_files = sorted(seq_dir.glob("GSM*.txt.gz"))
    print(f"  Found {len(plate_files)} MARS-seq plate files, aggregating per patient...", flush=True)
    pt_sums = {}
    pt_cells = {}
    pt_diag = {}
    for pf in plate_files:
        gsm = pf.name.split("_")[0]
        pt = gsm2patient.get(gsm, gsm)
        dg = gsm2diag.get(gsm, "")
        try:
            mat = pd.read_csv(pf, sep="\t", index_col=0)
        except Exception:
            continue
        col_sum = mat.sum(axis=0)
        keep_c = col_sum >= 300
        if keep_c.sum() == 0:
            continue
        s = mat.loc[:, keep_c].sum(axis=1)
        if pt not in pt_sums:
            pt_sums[pt] = s
            pt_cells[pt] = int(keep_c.sum())
            pt_diag[pt] = dg
        else:
            pt_sums[pt] = pt_sums[pt].add(s, fill_value=0.0)
            pt_cells[pt] += int(keep_c.sum())

    pb = pd.DataFrame(pt_sums).fillna(0.0)
    # Remove ERCC spike-ins
    pb = pb[~pb.index.astype(str).str.startswith("ERCC-")]
    pb_log = log2_cpm(pb)
    sc_pb = model.score(pb_log, include_benchmarks=True)
    sc_pb["n_cells"] = [pt_cells[p] for p in sc_pb.index]
    sc_pb["raw_diag"] = [pt_diag[p] for p in sc_pb.index]

    # Attach clinical age & iFISH from Table 1
    def norm_diag(p, raw_d):
        if p in meta_map:
            return str(meta_map[p]["diagnosis"])
        low = (str(p) + " " + str(raw_d)).lower()
        if "hip" in low or "control" in low or "healthy" in low or "nbm" in low:
            return "Healthy_Control"
        if "mgus" in low:
            return "MGUS"
        if "smm" in low:
            return "SMM"
        if "ndmm" in low or "newly" in low:
            return "NDMM"
        if "rrmm" in low or "relaps" in low:
            return "RRMM"
        if "al" in low or "amyloid" in low:
            return "AL"
        return raw_d or "Other"

    sc_pb["diagnosis"] = [norm_diag(p, d) for p, d in zip(sc_pb.index, sc_pb["raw_diag"])]
    sc_pb["age"] = [pd.to_numeric(meta_map.get(p, {}).get("age", np.nan), errors="coerce") for p in sc_pb.index]
    sc_pb["ifish"] = [meta_map.get(p, {}).get("ifish", "") for p in sc_pb.index]
    sc_pb.to_csv(RES_DIR / "gse117156_patient_pcclock.csv")
    print(f"  GSE117156 patients aggregated: {len(sc_pb)} | diagnoses={sc_pb['diagnosis'].value_counts().to_dict()}")
    print(sc_pb.groupby("diagnosis")[["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "age"]].mean().round(4).to_string())


def main():
    params = PCClockParams.load(RES_DIR / "pcclock_params_v1.json")
    model = PCClockModel(params)
    run_gse193531(model)
    run_gse118900(model)
    run_gse117156(model)
    print("\nDONE 04_wp2_singlecell_evolution.py", flush=True)


if __name__ == "__main__":
    main()
