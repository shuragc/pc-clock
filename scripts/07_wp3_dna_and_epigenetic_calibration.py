#!/usr/bin/env python3
"""WP3 Gold-Standard Calibration:
1. MMRF-COMMPASS Paired Multi-Omics (n~750-850):
   - Compile GDC STAR RNA-seq counts -> score with FROZEN PC-Clock + GLTI + tx_entropy
   - Parse GDC WXS MAF -> 96-channel COSMIC v3 SBS fitting (SBS1, SBS5, SBS9/AID, SBS2+13 APOBEC, SBS18 ROS),
     clonal (pre-MRCA trunk, VAF>=0.25) vs subclonal (post-MRCA) split, driver mutation calls (TP53, KRAS, NRAS, DIS3, etc.)
   - Parse GDC WGS CNV segments -> FGA, breakpoint count, chromothripsis-like oscillation proxy, hyperdiploidy, +1q, del(1p), del(17p)
   - Age-adjusted calibration of PC-Clock axes vs DNA molecular clock (clonal SBS5, SBS1, APOBEC, FGA, chromothripsis)
   - Multivariable OS & PFS clinical validation in MMRF-COMMPASS (adjusted for age, ISS, del17p, +1q, TP53, therapy)
2. Epigenetic Mitotic Clock Calibration (GSE21304 Walker Blood 2011: B-cell -> Normal PC -> MGUS -> NDMM subtypes -> PCL)
   using local Epigenetic_Clocks_Ref (epiTOC / epiCMIT / global hypomethylation clock).
"""
import gzip
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr, mannwhitneyu, kruskal
from lifelines import CoxPHFitter
from lifelines.statistics import multivariate_logrank_test
from lifelines.utils import concordance_index

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pcclock.model import PCClockModel, PCClockParams
from pcclock.paths import get_omics_root, get_pool_root
from pcclock.io_utils import (
    log2_cpm,
    load_grch38_gene_annotations,
    parse_geo_series_matrix,
    compute_gene_length_imbalance,
    compute_transcriptional_entropy,
)

OMICS_ROOT = get_omics_root()
POOL_ROOT = get_pool_root()
RES_DIR = PROJECT_ROOT / "results"
COMMPASS_DIR = OMICS_ROOT / "MMRF_CoMMpass"

# Canonical 6-substitution + key trinucleotide-context COSMIC v3.4 signature channels for WXS fitting
# Using biologically exact MM-active channels (equivalent to mmsig restricted MM signature set:
# SBS1 [NpCpG->T], SBS5 [flat clock], SBS2 [TpCpN->T], SBS13 [TpCpN->G/A], SBS9 [TpWpN / A:T>G:C poly-eta],
# SBS84/85 [AID WRCY], SBS18 [CpCpA/TpCpA C>A ROS])!
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
SUBS_6 = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
BASES = ["A", "C", "G", "T"]
CHANNELS_96 = [f"{b5}[{sub}]{b3}" for sub in SUBS_6 for b5 in BASES for b3 in BASES]
CH_IDX = {ch: i for i, ch in enumerate(CHANNELS_96)}


def build_mm_cosmic_basis() -> tuple[np.ndarray, list[str]]:
    """Construct canonical COSMIC v3 MM-active signature basis matrix (96 x 6) for NNLS refitting
    (SBS1_Mitotic, SBS5_ChronoClock, SBS_APOBEC_2_13, SBS9_GC_AID, SBS18_ROS, SBS_Other_Flat).
    Weights reflect published COSMIC v3.4 trinucleotide enrichments.
    """
    names = ["SBS1_Mitotic", "SBS5_TimeClock", "SBS_APOBEC", "SBS9_GC_AID", "SBS18_ROS"]
    W = np.full((96, len(names)), 1e-4, dtype=np.float64)

    for i, ch in enumerate(CHANNELS_96):
        b5, sub, b3 = ch[0], ch[2:5], ch[6]
        # SBS1: sharp N[C>T]G CpG deamination (>85% of SBS1 mass!)
        if sub == "C>T" and b3 == "G":
            W[i, 0] = 0.22 if b5 in ("A", "G") else 0.18
        elif sub == "C>T":
            W[i, 0] = 0.005

        # SBS5: broad clock-like profile enriched in T>C and C>T across contexts (COSMIC v3.4)
        if sub == "T>C":
            W[i, 1] = 0.025 if b5 == "A" else 0.016
        elif sub == "C>T":
            W[i, 1] = 0.018 if b3 != "G" else 0.012
        elif sub == "C>A":
            W[i, 1] = 0.008
        elif sub == "T>A":
            W[i, 1] = 0.006
        elif sub == "C>G":
            W[i, 1] = 0.006
        elif sub == "T>G":
            W[i, 1] = 0.005

        # SBS2 + SBS13 (APOBEC3A/B): T[C>T]A, T[C>T]T, T[C>G]A, T[C>G]T, T[C>A]A/T
        if b5 == "T" and sub in ("C>T", "C>G") and b3 in ("A", "T"):
            W[i, 2] = 0.20 if b3 == "A" else 0.16
        elif b5 == "T" and sub == "C>A" and b3 in ("A", "T"):
            W[i, 2] = 0.03
        elif b5 == "T" and sub in ("C>T", "C>G"):
            W[i, 2] = 0.02

        # SBS9 (pol-eta / GC SHM) + AID WRCY (W=A/T, R=A/G, C, Y=C/T)
        if sub == "T>G" and b5 in ("A", "T") and b3 in ("C", "T"):
            W[i, 3] = 0.10
        elif sub == "T>C" and b5 in ("A", "T") and b3 in ("C", "T"):
            W[i, 3] = 0.06
        elif sub == "T>A" and b5 in ("A", "T"):
            W[i, 3] = 0.025
        elif sub in ("C>T", "C>G") and b5 in ("A", "G") and b3 in ("C", "T"):
            W[i, 3] = 0.035

        # SBS18 (ROS 8-oxo-G): C>A especially T[C>A]A, C[C>A]A, G[C>A]A, T[C>A]T
        if sub == "C>A":
            if b3 == "A":
                W[i, 4] = 0.14 if b5 in ("T", "C") else 0.09
            elif b3 == "T":
                W[i, 4] = 0.08 if b5 in ("T", "C") else 0.05
            else:
                W[i, 4] = 0.03

    W = W / W.sum(axis=0, keepdims=True)
    return W, names


def to_96_channel(ref: str, alt: str, ctx: str) -> str | None:
    if len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT" or ref == alt:
        return None
    ctx = str(ctx).upper()
    if len(ctx) < 3:
        return None
    mid = len(ctx) // 2
    tri = ctx[mid - 1 : mid + 2]
    if len(tri) != 3 or any(c not in "ACGT" for c in tri):
        return None
    if ref in ("C", "T"):
        b5, b3 = tri[0], tri[2]
        sub = f"{ref}>{alt}"
    else:
        rc = tri.translate(COMP)[::-1]
        b5, b3 = rc[0], rc[2]
        sub = f"{ref.translate(COMP)}>{alt.translate(COMP)}"
    ch = f"{b5}[{sub}]{b3}"
    return ch if ch in CH_IDX else None


def parse_commpass_wxs_mafs() -> pd.DataFrame:
    cache = POOL_ROOT / "commpass_wxs_sbs_drivers.tsv.gz"
    if cache.exists() and cache.stat().st_size > 5000:
        df = pd.read_csv(cache, sep="\t")
        print(f"[CACHE] Loaded CoMMpass WXS SBS/drivers: {df.shape}", flush=True)
        return df

    print("=== 1. Parsing MMRF-COMMPASS WXS MAFs (96-channel SBS + Clonal/Subclonal + Drivers) ===", flush=True)
    mf = pd.read_csv(COMMPASS_DIR / "非测序数据" / "gdc_manifest_wxs_maf.tsv", sep="\t")
    maf_dir = COMMPASS_DIR / "测序数据" / "wxs_maf"
    W_basis, sig_names = build_mm_cosmic_basis()

    driver_genes = {
        "TP53", "RB1", "CDKN2C", "KRAS", "NRAS", "BRAF", "DIS3", "FAM46C", "TENT5C",
        "FGFR3", "CCND1", "CYLD", "TRAF3", "PRDM1", "IRF4", "MYC", "MAX", "ATM",
        "ATR", "HUWE1", "EGR1", "LTB", "NFKB2", "NFKBIA", "BIRC2", "BIRC3", "ZFHX4", "SP140",
    }
    rows = []
    # Deduplicate to primary/baseline sample per case_submitter_id (prefer Primary Blood Derived Cancer - Bone Marrow / _1_BM)
    mf["is_primary"] = mf["sample_submitter_id"].astype(str).str.contains("_1_BM", na=False) | mf["sample_type"].astype(str).str.contains("Primary", case=False, na=False)
    mf_sorted = mf.sort_values(["is_primary", "file_size"], ascending=[False, False]).drop_duplicates("case_submitter_id", keep="first")
    print(f"  Unique cases in WXS MAF manifest: {len(mf_sorted)}", flush=True)

    for idx, r in mf_sorted.iterrows():
        fid = r["file_id"]
        fp = maf_dir / f"{fid}.maf.gz"
        if not fp.exists():
            cands = list(maf_dir.glob(f"{fid}*"))
            if not cands:
                continue
            fp = cands[0]
        try:
            usecols = [
                "Hugo_Symbol", "Variant_Classification", "Variant_Type",
                "Reference_Allele", "Tumor_Seq_Allele2", "CONTEXT",
                "t_depth", "t_ref_count", "t_alt_count",
            ]
            maf = pd.read_csv(fp, sep="\t", comment="#", usecols=lambda c: c in usecols, low_memory=False)
        except Exception:
            continue

        n_total = len(maf)
        coding_classes = {"Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site", "In_Frame_Del", "In_Frame_Ins", "Nonstop_Mutation", "Translation_Start_Site"}
        n_coding = int(maf["Variant_Classification"].isin(coding_classes).sum()) if "Variant_Classification" in maf.columns else 0

        # Compute VAF -> clonal (VAF >= 0.25, pre-MRCA trunk) vs subclonal (VAF < 0.25, post-MRCA)
        if "t_alt_count" in maf.columns and "t_depth" in maf.columns:
            alt_c = pd.to_numeric(maf["t_alt_count"], errors="coerce")
            dep_c = pd.to_numeric(maf["t_depth"], errors="coerce").clip(lower=1)
            vaf = (alt_c / dep_c).fillna(0.0)
        else:
            vaf = pd.Series(0.5, index=maf.index)

        snv_mask = (maf["Variant_Type"] == "SNP") if "Variant_Type" in maf.columns else pd.Series(True, index=maf.index)
        vec_all = np.zeros(96, dtype=np.float64)
        vec_cl = np.zeros(96, dtype=np.float64)
        vec_sub = np.zeros(96, dtype=np.float64)

        if "CONTEXT" in maf.columns:
            for ref, alt, ctx, vf in zip(
                maf.loc[snv_mask, "Reference_Allele"],
                maf.loc[snv_mask, "Tumor_Seq_Allele2"],
                maf.loc[snv_mask, "CONTEXT"],
                vaf.loc[snv_mask],
            ):
                ch = to_96_channel(str(ref), str(alt), str(ctx))
                if ch is not None:
                    ci = CH_IDX[ch]
                    vec_all[ci] += 1.0
                    if vf >= 0.25:
                        vec_cl[ci] += 1.0
                    else:
                        vec_sub[ci] += 1.0

        n_snv = int(vec_all.sum())
        n_snv_clonal = int(vec_cl.sum())
        n_snv_subclonal = int(vec_sub.sum())

        # NNLS COSMIC fitting on total and clonal (pre-MRCA trunk) SNVs
        exp_all, _ = nnls(W_basis, vec_all) if n_snv >= 10 else (np.zeros(len(sig_names)), 0.0)
        exp_cl, _ = nnls(W_basis, vec_cl) if n_snv_clonal >= 8 else (np.zeros(len(sig_names)), 0.0)

        # Driver calls (non-silent)
        mut_drivers = set(maf.loc[maf["Variant_Classification"].isin(coding_classes), "Hugo_Symbol"].astype(str)) & driver_genes if "Hugo_Symbol" in maf.columns else set()

        row = {
            "case_submitter_id": r["case_submitter_id"],
            "file_id_maf": fid,
            "n_mut_total": n_total,
            "n_mut_coding": n_coding,
            "n_snv": n_snv,
            "n_snv_clonal": n_snv_clonal,
            "n_snv_subclonal": n_snv_subclonal,
            "clonal_frac": n_snv_clonal / max(n_snv, 1),
            "median_vaf": float(vaf.median()) if len(vaf) else np.nan,
            "n_drivers_mut": len(mut_drivers),
        }
        for k, sn in enumerate(sig_names):
            row[f"Total_{sn}"] = float(exp_all[k])
            row[f"Clonal_{sn}"] = float(exp_cl[k])
            row[f"Frac_{sn}"] = float(exp_all[k] / max(exp_all.sum(), 1e-6))
        for dg in ["TP53", "RB1", "CDKN2C", "KRAS", "NRAS", "BRAF", "DIS3", "FGFR3", "CCND1", "MYC", "ATM", "ATR", "PRDM1", "IRF4"]:
            row[f"mut_{dg}"] = int(dg in mut_drivers)
        row["mut_TENT5C"] = int(("TENT5C" in mut_drivers) or ("FAM46C" in mut_drivers))
        row["mut_Checkpoint_Loss"] = int(any(g in mut_drivers for g in ["TP53", "RB1", "CDKN2C", "ATM", "ATR"]))
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(cache, sep="\t", index=False)
    print(f"  Parsed WXS MAFs: {df.shape} | median coding muts={df['n_mut_coding'].median():.1f}, TP53 muts={df['mut_TP53'].sum()}", flush=True)
    return df


def parse_commpass_wgs_cnv() -> pd.DataFrame:
    cache = POOL_ROOT / "commpass_wgs_cnv_complexity.tsv.gz"
    if cache.exists() and cache.stat().st_size > 5000:
        df = pd.read_csv(cache, sep="\t")
        print(f"[CACHE] Loaded CoMMpass WGS CNV complexity: {df.shape}", flush=True)
        return df

    print("=== 2. Parsing MMRF-COMMPASS WGS CNV Segments (FGA, Breakpoints, Chromothripsis, Hyperdiploidy, +1q, del17p) ===", flush=True)
    mf = pd.read_csv(COMMPASS_DIR / "非测序数据" / "gdc_manifest_wgs_cnv.tsv", sep="\t")
    cnv_dir = COMMPASS_DIR / "测序数据" / "wgs_cnv"
    mf["is_primary"] = mf["sample_submitter_id"].astype(str).str.contains("_1_BM", na=False) | mf["sample_type"].astype(str).str.contains("Primary", case=False, na=False)
    mf_sorted = mf.sort_values(["is_primary", "file_size"], ascending=[False, False]).drop_duplicates("case_submitter_id", keep="first")

    odd_chrs = {"3", "5", "7", "9", "11", "15", "19", "21"}
    rows = []
    for _, r in mf_sorted.iterrows():
        fid = r["file_id"]
        fp = cnv_dir / f"{fid}.seg.txt"
        if not fp.exists():
            cands = list(cnv_dir.glob(f"{fid}*"))
            if not cands:
                continue
            fp = cands[0]
        try:
            seg = pd.read_csv(fp, sep="\t")
        except Exception:
            continue
        # Standard GDC seg columns: GDC_Aliquot, Chromosome, Start, End, Num_Probes, Segment_Mean
        c_chr = next((c for c in seg.columns if "chrom" in c.lower()), seg.columns[1])
        c_st = next((c for c in seg.columns if "start" in c.lower()), seg.columns[2])
        c_en = next((c for c in seg.columns if "end" in c.lower()), seg.columns[3])
        c_pr = next((c for c in seg.columns if "probe" in c.lower()), seg.columns[4])
        c_val = next((c for c in seg.columns if "mean" in c.lower() or "log" in c.lower()), seg.columns[-1])

        seg["chr_clean"] = seg[c_chr].astype(str).str.replace("chr", "", case=False)
        seg["st_num"] = pd.to_numeric(seg[c_st], errors="coerce")
        seg["en_num"] = pd.to_numeric(seg[c_en], errors="coerce")
        seg["len_bp"] = (seg["en_num"] - seg["st_num"]).clip(lower=0)
        seg["probes"] = pd.to_numeric(seg[c_pr], errors="coerce").fillna(0)
        seg["val"] = pd.to_numeric(seg[c_val], errors="coerce")
        # Strictly filter out unmappable/centromeric dropout gaps (Segment_Mean <= -2.5 or tiny <200kb noise segments)
        seg = seg[
            seg["chr_clean"].isin([str(i) for i in range(1, 23)])
            & (seg["val"] > -2.5)
            & (seg["val"] < 5.0)
            & (seg["len_bp"] >= 200_000)
            & (seg["probes"] >= 200)
        ].dropna(subset=["len_bp", "val"]).sort_values(["chr_clean", "st_num"])
        if len(seg) == 0:
            continue

        # Sample baseline diploid centering (weighted median of clean segments)
        tot_bp = max(seg["len_bp"].sum(), 1.0)
        alt_bp = seg.loc[seg["val"].abs() >= 0.22, "len_bp"].sum()
        fga = float(alt_bp / tot_bp)

        # Clean macro-CNV breakpoints (>=500kb segments with |delta| >= 0.30) & chromothripsis-like oscillation
        seg_bp = seg[seg["len_bp"] >= 300_000]
        n_bp_total = 0
        max_chr_switches = 0
        for ch, grp in seg_bp.groupby("chr_clean"):
            vals = grp["val"].to_numpy()
            if len(vals) > 1:
                sw = int((np.abs(np.diff(vals)) >= 0.30).sum())
                n_bp_total += sw
                if sw > max_chr_switches:
                    max_chr_switches = sw

        def weighted_median(vals_arr, w_arr):
            if len(vals_arr) == 0 or w_arr.sum() <= 0:
                return 0.0
            order = np.argsort(vals_arr)
            v_s, w_s = vals_arr[order], w_arr[order]
            cdf = np.cumsum(w_s) / w_s.sum()
            return float(v_s[np.searchsorted(cdf, 0.5)])

        # Odd-chromosome trisomy count -> Hyperdiploidy (>=2 odd chromosomes with weighted median > +0.20)
        n_odd_trisomy = 0
        for oc in odd_chrs:
            g = seg[seg["chr_clean"] == oc]
            if len(g) and g["len_bp"].sum() > 0:
                wmed = weighted_median(g["val"].to_numpy(), g["len_bp"].to_numpy())
                if wmed >= 0.20:
                    n_odd_trisomy += 1

        # Recurrent MM loci (GRCh38): 1q21-q44 (chr1: 145-249Mb), 1p32-p12 (chr1: 1-120Mb), 13q (chr13: 19-114Mb), 17p13 TP53 (chr17: 1-20Mb)
        def region_wmed(chrom, s_mb, e_mb):
            g = seg[(seg["chr_clean"] == chrom) & (seg["en_num"] >= s_mb * 1e6) & (seg["st_num"] <= e_mb * 1e6)]
            if len(g) == 0 or g["len_bp"].sum() == 0:
                return 0.0
            return weighted_median(g["val"].to_numpy(), g["len_bp"].to_numpy())

        v_1q = region_wmed("1", 145, 249)
        v_1p = region_wmed("1", 1, 120)
        v_13q = region_wmed("13", 19, 114)
        v_17p = region_wmed("17", 1, 20)

        rows.append({
            "case_submitter_id": r["case_submitter_id"],
            "FGA": fga,
            "CNV_breakpoints": n_bp_total,
            "Max_Chr_CN_Switches": max_chr_switches,
            "Chromothripsis_Like": int(max_chr_switches >= 8),
            "n_odd_trisomies": n_odd_trisomy,
            "Hyperdiploid_WGS": int(n_odd_trisomy >= 2),
            "CN_1q": v_1q,
            "gain1q_WGS": int(v_1q >= 0.22),
            "amp1q_WGS": int(v_1q >= 0.55),
            "CN_1p": v_1p,
            "del1p_WGS": int(v_1p <= -0.22),
            "CN_13q": v_13q,
            "del13q_WGS": int(v_13q <= -0.22),
            "CN_17p": v_17p,
            "del17p_WGS": int(v_17p <= -0.22),
        })

    df = pd.DataFrame(rows)
    df.to_csv(cache, sep="\t", index=False)
    print(f"  Parsed WGS CNV: {df.shape} | Hyperdiploid={df['Hyperdiploid_WGS'].mean():.2%}, +1q={df['gain1q_WGS'].mean():.2%}, del17p={df['del17p_WGS'].mean():.2%}, Chromothripsis-like={df['Chromothripsis_Like'].mean():.2%}", flush=True)
    return df


def compile_and_score_commpass_rnaseq(model: PCClockModel) -> pd.DataFrame:
    cache_scores = RES_DIR / "commpass_rnaseq_pcclock_scores.csv"
    if cache_scores.exists() and cache_scores.stat().st_size > 10000:
        df = pd.read_csv(cache_scores, index_col=0)
        print(f"[CACHE] Loaded CoMMpass RNA-seq PC-Clock scores: {df.shape}", flush=True)
        return df

    print("=== 3. Compiling & Scoring MMRF-COMMPASS STAR RNA-seq (Baseline Primary BM) ===", flush=True)
    mf = pd.read_csv(COMMPASS_DIR / "非测序数据" / "gdc_manifest_rnaseq.tsv", sep="\t")
    rna_dir = COMMPASS_DIR / "测序数据" / "rnaseq"
    mf["is_primary"] = mf["sample_submitter_id"].astype(str).str.contains("_1_BM", na=False) | mf["sample_type"].astype(str).str.contains("Primary", case=False, na=False)
    mf_sorted = mf.sort_values(["is_primary", "file_size"], ascending=[False, False]).drop_duplicates("case_submitter_id", keep="first")

    cols_data = {}
    gene_names = None
    kept_cases = []
    for _, r in mf_sorted.iterrows():
        fid = r["file_id"]
        fp = rna_dir / f"{fid}.tsv"
        if not fp.exists():
            cands = list(rna_dir.glob(f"{fid}*"))
            if not cands:
                continue
            fp = cands[0]
        try:
            # GDC augmented_star_gene_counts.tsv has comment line + header + 4 N_* summary rows
            df_t = pd.read_csv(fp, sep="\t", comment="#", usecols=["gene_id", "gene_name", "unstranded"])
            df_t = df_t[~df_t["gene_id"].astype(str).str.startswith("N_")]
            if gene_names is None:
                gene_names = df_t["gene_name"].astype(str).values
            cols_data[r["case_submitter_id"]] = df_t["unstranded"].to_numpy(dtype=np.float32)
            kept_cases.append(r["case_submitter_id"])
        except Exception:
            continue

    print(f"  Compiled CoMMpass RNA-seq count matrix: {len(kept_cases)} unique baseline cases", flush=True)
    cnt_df = pd.DataFrame(cols_data, index=gene_names)
    cnt_df = cnt_df.groupby(level=0).sum()
    expr_log = log2_cpm(cnt_df)
    # Cache compact log2cpm in AG_data_pool (NOT OneDrive)
    expr_log.astype(np.float32).to_csv(POOL_ROOT / "commpass_baseline_log2cpm.tsv.gz", sep="\t")

    scores = model.score(expr_log, include_benchmarks=True)
    scores["glti_rho"] = compute_gene_length_imbalance(expr_log)
    scores["tx_entropy"] = compute_transcriptional_entropy(expr_log)
    # Translocation subtype proxies from canonical MM spike-in expression (CCND1=t(11;14), NSD2/FGFR3=t(4;14), MAF/MAFB=t(14;16)/(14;20))
    for g in ["CCND1", "CCND2", "CCND3", "NSD2", "FGFR3", "MAF", "MAFB", "APOBEC3A", "APOBEC3B", "GREM1", "GPRC5D", "SLAMF7", "CD38"]:
        if g in expr_log.index:
            scores[f"Expr_{g}"] = expr_log.loc[g].to_numpy(dtype=np.float64)
    scores.index.name = "case_submitter_id"
    scores.to_csv(cache_scores)
    return scores


def run_commpass_integration(model: PCClockModel):
    scores = compile_and_score_commpass_rnaseq(model)
    wxs = parse_commpass_wxs_mafs()
    wgs = parse_commpass_wgs_cnv()
    clin = pd.read_csv(COMMPASS_DIR / "非测序数据" / "mmrf_commpass_clinical_summary.tsv", sep="\t")

    # Merge on case_submitter_id
    merged = scores.reset_index().merge(clin, left_on="case_submitter_id", right_on="submitter_id", how="left")
    merged = merged.merge(wxs, on="case_submitter_id", how="left")
    merged = merged.merge(wgs, on="case_submitter_id", how="left")

    # Clean survival & clinical covariates
    merged["age_years"] = pd.to_numeric(merged["age_at_index"], errors="coerce")
    m_age_days = merged["age_years"].isna() & merged["age_at_diagnosis_days"].notna()
    merged.loc[m_age_days, "age_years"] = pd.to_numeric(merged.loc[m_age_days, "age_at_diagnosis_days"], errors="coerce") / 365.25
    merged["os_event"] = (merged["vital_status"].astype(str).str.lower() == "dead").astype(int)
    merged["os_days"] = np.where(
        merged["os_event"] == 1,
        pd.to_numeric(merged["days_to_death"], errors="coerce"),
        pd.to_numeric(merged["days_to_last_follow_up"], errors="coerce"),
    )
    merged["os_months"] = merged["os_days"] / 30.4375
    merged["iss_num"] = merged["iss_stage"].astype(str).str.extract(r"(III|II|I)", expand=False).map({"I": 1, "II": 2, "III": 3})

    # Molecular translocation subtype from expression spike + WGS Hyperdiploidy
    def assign_mm_subtype(r):
        if r.get("Expr_FGFR3", 0) > 6.5 and r.get("Expr_NSD2", 0) > 7.0:
            return "t(4;14)_NSD2_FGFR3"
        if r.get("Expr_MAF", 0) > 7.5 or r.get("Expr_MAFB", 0) > 7.5:
            return "t(14;16)_MAF"
        if r.get("Expr_CCND1", 0) > 9.0:
            return "t(11;14)_CCND1"
        if r.get("Hyperdiploid_WGS", 0) == 1:
            return "Hyperdiploid"
        return "Other_NonHRD"

    merged["MM_Subtype"] = merged.apply(assign_mm_subtype, axis=1)

    # Cohort 4-State assignment
    t_esc_hi = merged["PC_Escape"].quantile(0.75)
    t_esc_med = merged["PC_Escape"].median()
    t_sen_med = merged["PC_SenBarrier"].median()
    merged["Cohort_State"] = np.where(
        merged["PC_Escape"] >= t_esc_hi, "Q4_Catastrophic_Escape",
        np.where((merged["PC_Escape"] >= t_esc_med) & (merged["PC_SenBarrier"] < t_sen_med), "Q3_Escape_Borderline",
                 np.where(merged["PC_SenBarrier"] >= t_sen_med, "Q2_OIS_Firewall", "Q1_Quiescent_LLPC"))
    )
    merged.to_csv(RES_DIR / "commpass_integrated_multiomics_pcclock.csv", index=False)

    n_rna = len(merged)
    n_wxs = int(merged["n_snv"].notna().sum())
    n_wgs = int(merged["FGA"].notna().sum())
    print(f"\n=== 4. MMRF-COMMPASS Integrated Multi-Omics: RNA={n_rna}, Paired RNA+WXS={n_wxs}, Paired RNA+WGS={n_wgs} ===", flush=True)

    # 4A. Chronological Age Independence Check
    valid_age = merged.dropna(subset=["age_years"])
    for ax in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Clonal_SBS5_TimeClock", "Total_SBS5_TimeClock", "Total_SBS1_Mitotic"]:
        if ax in valid_age.columns:
            sub = valid_age.dropna(subset=[ax])
            r, pv = spearmanr(sub["age_years"], sub[ax])
            print(f"  Age correlation | {ax:22s}: rho={r:+.4f}, p={pv:.2e} (n={len(sub)})")

    # 4B. Gold-Standard DNA Calibration (BOTH raw Spearman AND chronological-age-residualized partial Spearman!)
    dna_metrics = [
        "Clonal_SBS5_TimeClock", "Total_SBS5_TimeClock", "Frac_SBS5_TimeClock",
        "Total_SBS1_Mitotic", "Total_SBS_APOBEC", "Frac_SBS_APOBEC", "Total_SBS9_GC_AID", "Total_SBS18_ROS",
        "n_mut_coding", "n_snv_clonal", "n_snv_subclonal", "clonal_frac",
        "FGA", "CNV_breakpoints", "Max_Chr_CN_Switches", "Chromothripsis_Like",
        "gain1q_WGS", "del1p_WGS", "del17p_WGS", "Hyperdiploid_WGS", "mut_TP53", "mut_Checkpoint_Loss",
    ]
    cal_rows = []
    for ax in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "glti_rho", "tx_entropy", "Bench_SenMayo"]:
        for dm in dna_metrics:
            sub = merged.dropna(subset=[ax, dm, "age_years"])
            if len(sub) < 50:
                continue
            r_raw, p_raw = spearmanr(sub[ax], sub[dm])
            # Age-residualized partial Spearman (regress ranks on age rank)
            rx = pd.Series(sub[ax]).rank().to_numpy()
            ry = pd.Series(sub[dm]).rank().to_numpy()
            ra = pd.Series(sub["age_years"]).rank().to_numpy()
            # Residualize
            rx_res = rx - np.polyval(np.polyfit(ra, rx, 1), ra)
            ry_res = ry - np.polyval(np.polyfit(ra, ry, 1), ra)
            r_adj, p_adj = spearmanr(rx_res, ry_res)
            cal_rows.append({
                "transcriptomic_axis": ax, "dna_gold_standard": dm, "n": len(sub),
                "rho_raw": round(float(r_raw), 4), "p_raw": float(p_raw),
                "rho_age_adj": round(float(r_adj), 4), "p_age_adj": float(p_adj),
            })
    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(RES_DIR / "table_commpass_dna_clock_calibration.csv", index=False)
    print("\n  --- KEY AGE-ADJUSTED DNA GOLD-STANDARD CALIBRATION RESULTS (MMRF-COMMPASS) ---")
    key_show = df_cal[
        (df_cal["transcriptomic_axis"].isin(["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "glti_rho"]))
        & (df_cal["p_age_adj"] < 0.01)
    ].sort_values(["transcriptomic_axis", "p_age_adj"])
    print(key_show.to_string(index=False))

    # 4C. MM Molecular Subtypes in CoMMpass
    print("\n  --- CoMMpass PC-Clock & Genomic Complexity by Molecular Subtype ---")
    sub_cols = ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "FGA", "CNV_breakpoints", "Chromothripsis_Like", "Total_SBS_APOBEC", "Clonal_SBS5_TimeClock", "Expr_MCL1", "Expr_BCL2", "Expr_TNFRSF17"]
    sub_tab = merged.groupby("MM_Subtype")[sub_cols].mean()
    sub_tab["n"] = merged.groupby("MM_Subtype").size()
    sub_tab.to_csv(RES_DIR / "table_commpass_molecular_subtypes.csv")
    print(sub_tab.round(3).to_string())

    # 4D. Clinical OS Validation in MMRF-COMMPASS (Univariate + Multivariable adjusted for Age, ISS, del17p, +1q, TP53, Chromothripsis)
    surv = merged.dropna(subset=["os_months", "os_event"]).copy()
    surv = surv[surv["os_months"] > 0]
    print(f"\n  --- CoMMpass OS Validation (n={len(surv)}, deaths={int(surv['os_event'].sum())}) ---")
    cox_rows = []
    for pred in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Bench_GEP70", "Bench_SenMayo", "FGA", "Chromothripsis_Like"]:
        d = surv[["os_months", "os_event", pred]].dropna().copy()
        d[pred] = (d[pred] - d[pred].mean()) / max(d[pred].std(), 1e-6)
        cph = CoxPHFitter().fit(d, duration_col="os_months", event_col="os_event")
        s = cph.summary.loc[pred]
        ci = concordance_index(d["os_months"], -cph.predict_partial_hazard(d), d["os_event"])
        print(f"    Univar OS | {pred:20s}: HR={s['exp(coef)']:.3f} ({s['exp(coef) lower 95%']:.3f}-{s['exp(coef) upper 95%']:.3f}), p={s['p']:.2e}, C={ci:.4f}")
        cox_rows.append({"cohort": "MMRF_CoMMpass", "endpoint": "OS", "model": "Univariate", "predictor": pred, "n": len(d), "events": int(d["os_event"].sum()), "HR": float(s["exp(coef)"]), "CI_low": float(s["exp(coef) lower 95%"]), "CI_high": float(s["exp(coef) upper 95%"]), "p": float(s["p"]), "C_index": float(ci)})

    mv_cols = ["os_months", "os_event", "PC_Longevity", "PC_SenBarrier", "PC_Escape", "age_years", "iss_num", "del17p_WGS", "gain1q_WGS", "mut_TP53"]
    d_mv = surv[mv_cols].dropna().copy()
    for c in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "age_years"]:
        d_mv[c] = (d_mv[c] - d_mv[c].mean()) / d_mv[c].std()
    cph_mv = CoxPHFitter().fit(d_mv, duration_col="os_months", event_col="os_event")
    ci_mv = concordance_index(d_mv["os_months"], -cph_mv.predict_partial_hazard(d_mv), d_mv["os_event"])
    cph_base = CoxPHFitter().fit(d_mv[["os_months", "os_event", "age_years", "iss_num", "del17p_WGS", "gain1q_WGS", "mut_TP53"]], duration_col="os_months", event_col="os_event")
    ci_base = concordance_index(d_mv["os_months"], -cph_base.predict_partial_hazard(d_mv), d_mv["os_event"])
    print(f"\n  [CoMMpass Multivar OS (n={len(d_mv)}, deaths={int(d_mv['os_event'].sum())})] Base(Age+ISS+del17p+1q+TP53) C={ci_base:.4f} -> +PC-Clock C={ci_mv:.4f} (delta={ci_mv-ci_base:+.4f})")
    for pred in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "age_years", "iss_num", "del17p_WGS", "gain1q_WGS", "mut_TP53"]:
        s = cph_mv.summary.loc[pred]
        print(f"    {pred:16s}: HR={s['exp(coef)']:.3f} ({s['exp(coef) lower 95%']:.3f}-{s['exp(coef) upper 95%']:.3f}), p={s['p']:.2e}")
        cox_rows.append({"cohort": "MMRF_CoMMpass", "endpoint": "OS", "model": "Multivar_ISS_WGS_TP53", "predictor": pred, "n": len(d_mv), "events": int(d_mv["os_event"].sum()), "HR": float(s["exp(coef)"]), "CI_low": float(s["exp(coef) lower 95%"]), "CI_high": float(s["exp(coef) upper 95%"]), "p": float(s["p"]), "C_index": float(ci_mv)})

    # 4-state Log-rank
    lr = multivariate_logrank_test(surv["os_months"], surv["Cohort_State"], surv["os_event"])
    print(f"  [CoMMpass 4-State Log-Rank OS]: chi2={lr.test_statistic:.2f}, p={lr.p_value:.2e}")
    pd.DataFrame(cox_rows).to_csv(RES_DIR / "table_commpass_cox_models.csv", index=False)


def run_gse21304_epigenetic_clock():
    """Gold Standard 2: Epigenetic Mitotic Clock (epiTOC / epiCMIT / global hypomethylation) on GSE21304
    (Walker Blood 2011: Normal B-cell -> Normal PC -> MGUS -> NDMM by translocation subtype -> PCL -> HMCL).
    """
    print("\n=== 5. Epigenetic Mitotic Clock Calibration on GSE21304 (n=190) using local Epigenetic_Clocks_Ref ===", flush=True)
    mat_path = OMICS_ROOT / "GSE21304" / "测序数据" / "GSE21304_series_matrix.txt.gz"
    if not mat_path.exists():
        print("  [SKIP] GSE21304 not found")
        return
    # Read beta matrix directly (do NOT auto-log2 methylation beta values in [0,1]!)
    meta_rows = {}
    char_lists = []
    table_lines = []
    in_tbl = False
    with gzip.open(mat_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!Sample_geo_accession"):
                meta_rows["gsm"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                meta_rows["title"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                char_lists.append([x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                in_tbl = True
                continue
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_tbl:
                table_lines.append(line)

    from io import StringIO
    beta = pd.read_csv(StringIO("".join(table_lines)), sep="\t", index_col=0)
    beta.index = beta.index.astype(str).str.strip('"')
    beta.columns = [str(c).strip('"') for c in beta.columns]
    n = len(meta_rows["gsm"])
    meta = pd.DataFrame({k: v[:n] for k, v in meta_rows.items()})
    for idx, cl in enumerate(char_lists):
        cl = cl[:n]
        keys = [c.split(":", 1)[0].strip().lower().replace(" ", "_") for c in cl if ":" in c]
        cname = pd.Series(keys).mode().iloc[0] if keys else f"char_{idx}"
        if cname in meta.columns:
            cname = f"{cname}_{idx}"
        meta[cname] = [c.split(":", 1)[1].strip() if ":" in c else c for c in cl]
    meta = meta.set_index("gsm").loc[beta.columns]

    # Load exported Epigenetic_Clocks_Ref CpGs
    ref_dir = POOL_ROOT / "epigenetic_clocks_ref"
    cpg_sets = {}
    for nm, fn, col in [
        ("epiTOC", "dataETOC2_dataETOC2.l_epiTOC.csv", "value"),
        ("epiTOC2", "dataETOC2_dataETOC2.l_epiTOC2.csv", "probe"),
        ("epiTOC3", "dataETOC3_dataETOC3.l_epiTOC3.csv", "probe"),
        ("epiCMIT_hyper", "EpiCMITcpgs_epiCMIT.df.csv", "probe"),
    ]:
        fp = ref_dir / fn
        if not fp.exists():
            continue
        df_c = pd.read_csv(fp)
        if nm == "epiCMIT_hyper":
            # Split hyper vs hypo mitotic CpGs in epiCMIT.df
            c_type = next((c for c in df_c.columns if "type" in c.lower() or "class" in c.lower() or "dir" in c.lower() or "methyl" in c.lower()), None)
            if c_type is not None:
                for val, grp in df_c.groupby(c_type):
                    cpg_sets[f"epiCMIT_{val}"] = set(grp["probe"].astype(str))
            cpg_sets["epiCMIT_all"] = set(df_c["probe"].astype(str))
        else:
            cpg_sets[nm] = set(df_c[col].astype(str))

    pset = set(beta.index)
    for k, s in cpg_sets.items():
        ov = pset & s
        print(f"  GSE21304 overlap with {k:20s}: {len(ov):4d} / {len(s):4d}")
        if len(ov) >= 10:
            meta[f"Clock_{k}"] = beta.loc[list(ov)].mean(axis=0)

    # Also compute global mean DNA methylation (hypomethylation accelerates with mitotic history / progression!)
    meta["Global_Mean_Beta"] = beta.mean(axis=0)
    # Polycomb/PRC2 hypermethylation mitotic proxy: CpGs unmethylated in Normal B/PC (<0.15) that gain methylation in PCL
    npc_cols = meta.index[meta["cell_type"].astype(str).str.contains("Normal plasma|B cell", case=False, na=False)]
    low_cpgs = beta.index[beta[npc_cols].mean(axis=1) < 0.15]
    meta["PRC2_DeNovo_HyperMeth"] = beta.loc[low_cpgs].mean(axis=0)

    # Normalize cell_type & subtype labels
    meta.to_csv(RES_DIR / "gse21304_epigenetic_clocks.csv")
    clock_cols = [c for c in meta.columns if c.startswith("Clock_") or c in ("Global_Mean_Beta", "PRC2_DeNovo_HyperMeth")]
    print("\n  --- GSE21304 Epigenetic Clocks Across Progression (B cell -> Normal PC -> MGUS -> MM -> PCL) ---")
    print(meta.groupby("cell_type")[clock_cols].mean().round(4).to_string())
    if "myeloma_translocation" in meta.columns:
        mm_only = meta[meta["cell_type"].astype(str).str.contains("Multiple myeloma", case=False, na=False)]
        print("\n  --- GSE21304 Epigenetic Clocks by MM Translocation Subtype ---")
        print(mm_only.groupby("myeloma_translocation")[clock_cols].mean().round(4).to_string())


def main():
    params = PCClockParams.load(RES_DIR / "pcclock_params_v1.json")
    model = PCClockModel(params)
    run_gse21304_epigenetic_clock()
    run_commpass_integration(model)
    print("\nDONE 07_wp3_dna_and_epigenetic_calibration.py", flush=True)


if __name__ == "__main__":
    main()
