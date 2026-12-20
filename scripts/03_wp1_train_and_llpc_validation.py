#!/usr/bin/env python3
"""WP1 & WP2 Core:
1. Extract chronological-age drift genes from local healthy adult BM scRNA-seq (GSE120221, ages 30-60+).
2. Train orthogonal PC-Clock strictly on FACS-sorted normal human plasma cell maturation (GSE175384, n=41 healthy
   spanning 6 stages from Plasmablast -> Circulating PC -> CD19+ SLPC -> CD19-CD81- Deep LLPC) + MGUS anchor (n=6),
   with ZERO survival or MM outcome leakage.
3. Benchmark naive senescence scores (SenMayo, CellAge, Fridman, AntiProlif) vs orthogonal PC-Clock on healthy LLPCs.
4. Independently validate frozen PC-Clock on 5-donor FACS-sorted human BM single-cell LLPC atlas (GSE230705: popA/popB/popD).
"""
import gzip
import io
import os
import sys
import tarfile
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.io import mmread
from scipy.stats import spearmanr, mannwhitneyu, kruskal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pcclock.model import PCClockModel, score_gene_set_rank
from pcclock.io_utils import (
    log2_cpm,
    load_grch38_gene_annotations,
    compute_gene_length_imbalance,
    compute_transcriptional_entropy,
)

from pcclock.paths import get_omics_root, get_pool_root

OMICS_ROOT = get_omics_root()
POOL_ROOT = get_pool_root()
RES_DIR = PROJECT_ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
POOL_ROOT.mkdir(parents=True, exist_ok=True)


def extract_age_drift_genes_gse120221() -> tuple[set, pd.DataFrame]:
    """Build donor-level pseudobulk from GSE120221 healthy BM (ages 24-84/30-60+) to flag host chronological age-drift genes."""
    cache_tsv = POOL_ROOT / "gse120221_donor_age_drift.tsv.gz"
    if cache_tsv.exists():
        df_age = pd.read_csv(cache_tsv, sep="\t")
        drift = set(df_age[(df_age["rho_age"].abs() >= 0.50) & (df_age["pval_age"] < 0.05)]["gene"])
        print(f"[CACHE] GSE120221 age-drift loaded: {len(df_age)} genes tested, {len(drift)} age-drift genes flagged")
        return drift, df_age

    print("=== 1. Extracting chronological age-drift genes from GSE120221 healthy BM ===", flush=True)
    sm_cands = list((OMICS_ROOT / "GSE120221").rglob("*series_matrix*.gz"))
    if not sm_cands:
        print("  [WARN] GSE120221 series_matrix not found; skipping age-drift filter")
        return set(), pd.DataFrame()
    sm_path = sm_cands[0]
    gsms, titles, ages = [], [], []
    with gzip.open(sm_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!Sample_geo_accession"):
                gsms = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1") and "age:" in line.lower():
                raw = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                for r in raw:
                    nums = [int(s) for s in r.replace("years", " ").replace("old", " ").split() if s.isdigit()]
                    ages.append(nums[0] if nums else np.nan)
    meta_bm = pd.DataFrame({"gsm": gsms, "title": titles, "age": ages}).dropna(subset=["age"])
    print(f"  GSE120221 donors with age: n={len(meta_bm)}, age range={meta_bm['age'].min():.0f}-{meta_bm['age'].max():.0f}")

    tar_path = OMICS_ROOT / "GSE120221" / "测序数据" / "GSE120221_RAW.tar"
    pb_cols = {}
    with tarfile.open(tar_path, "r") as tf:
        names = tf.getnames()
        for _, row in meta_bm.iterrows():
            gsm = row["gsm"]
            g_files = [n for n in names if n.startswith(gsm + "_") and "genes" in n]
            m_files = [n for n in names if n.startswith(gsm + "_") and "matrix" in n]
            if not g_files or not m_files:
                continue
            with gzip.open(tf.extractfile(g_files[0]), "rt", encoding="utf-8", errors="replace") as fg:
                genes = [l.strip().split("\t")[1] if "\t" in l else l.strip() for l in fg if l.strip()]
            with gzip.open(tf.extractfile(m_files[0]), "rb") as fm:
                mat = mmread(fm).tocsr()
            # Sum across all cells in donor to get robust donor pseudobulk
            sums = np.asarray(mat.sum(axis=1)).ravel()
            s = pd.Series(sums, index=genes)
            s = s.groupby(level=0).sum()
            pb_cols[gsm] = s

    pb_df = pd.DataFrame(pb_cols).fillna(0.0)
    pb_log = log2_cpm(pb_df)
    age_vec = meta_bm.set_index("gsm").loc[pb_log.columns, "age"].to_numpy(dtype=np.float64)
    # Deduplicate same donor (e.g., C1/Ck/C2) by averaging per donor letter if needed, here correlate across all samples
    age_rows = []
    for g in pb_log.index:
        v = pb_log.loc[g].to_numpy(dtype=np.float64)
        if np.std(v) < 0.1 or np.mean(v) < 1.0:
            continue
        rho, pval = spearmanr(v, age_vec)
        if np.isfinite(rho):
            age_rows.append({"gene": g, "rho_age": float(rho), "pval_age": float(pval)})
    df_age = pd.DataFrame(age_rows)
    df_age.to_csv(cache_tsv, sep="\t", index=False)
    drift = set(df_age[(df_age["rho_age"].abs() >= 0.50) & (df_age["pval_age"] < 0.05)]["gene"])
    print(f"  GSE120221 pseudobulk: {pb_log.shape}, age-drift genes (|rho|>=0.50, p<0.05): {len(drift)}", flush=True)
    return drift, df_age


def load_gse175384():
    """Load GSE175384 normal human FACS-sorted PC maturation (n=41) + MGUS (n=6) + AL (n=32) + MM (n=32)."""
    print("\n=== 2. Loading GSE175384 (Normal 6-stage PC maturation + MGUS + AL + MM) ===", flush=True)
    clin = pd.read_csv(OMICS_ROOT / "GSE175384" / "非测序数据" / "GSE175384_GEO_clinical_table.tsv", sep="\t")
    cnt = pd.read_csv(OMICS_ROOT / "GSE175384" / "测序数据" / "GSE175384_Counts.txt.gz", sep="\t", index_col=0)
    # Match counts column prefix (RNAseq1, RNAseq2, ...) to Sample_title prefix
    clin["sample_id"] = clin["Sample_title"].str.split("_").str[0]
    clin = clin[clin["sample_id"].isin(cnt.columns)].copy()
    cnt = cnt[clin["sample_id"].tolist()]

    # Map Ensembl IDs if needed (check index)
    if str(cnt.index[0]).startswith("ENSG"):
        ann = load_grch38_gene_annotations().drop_duplicates("ensembl_id")
        ens2sym = dict(zip(ann["ensembl_id"], ann["hgnc_symbol"]))
        cnt["_sym"] = [ens2sym.get(str(i).split(".")[0], "") for i in cnt.index]
        cnt = cnt[cnt["_sym"].str.len() > 0].groupby("_sym").sum()
    else:
        cnt = cnt.groupby(level=0).sum()

    expr = log2_cpm(cnt)

    # Parse exact biological maturation stage for the 41 healthy samples
    def parse_stage(row):
        diag = row["char_diagnosis"]
        tit = row["Sample_title"]
        if diag == "Healthy adult":
            if "Plasmablasts" in tit:
                return 0, "0_PB_Normal"
            if "Circulating_PCs" in tit:
                return 1, "1_CircPC_Normal"
            if "CD39posCD19posCD81pos" in tit:
                return 2, "2_BM_SLPC_CD39pCD19p"
            if "CD39negCD19posCD81pos" in tit:
                return 3, "3_BM_SLPC_CD39nCD19p"
            if "CD39negCD19negCD81pos" in tit:
                return 4, "4_BM_EarlyLLPC_CD19nCD81p"
            if "CD39negCD19negCD81neg" in tit:
                return 5, "5_BM_DeepLLPC_CD19nCD81n"
            return np.nan, "Normal_Other"
        if diag == "MGUS":
            return 6, "6_MGUS"
        if diag == "AL amyloidosis":
            return 7, "7_AL_Amyloidosis"
        if diag == "Multiple myeloma":
            return 8, "8_Active_MM"
        return np.nan, diag

    parsed = clin.apply(parse_stage, axis=1)
    clin["stage_num"] = [p[0] for p in parsed]
    clin["stage_label"] = [p[1] for p in parsed]
    clin = clin.set_index("sample_id")
    print("  GSE175384 expr shape:", expr.shape)
    print("  Stage counts:\n", clin["stage_label"].value_counts().sort_index().to_string())
    return expr, clin


def validate_gse230705_singlecell(model: PCClockModel):
    """Independent validation of frozen PC-Clock on Duan Cell Reports 2023 (GSE230705: 5 donors x popA/popB/popD)."""
    print("\n=== 4. Independent Single-Cell LLPC Validation on GSE230705 (5 donors x popA/popB/popD) ===", flush=True)
    p230 = OMICS_ROOT / "GSE230705" / "测序数据"
    h5s = sorted(p230.glob("*.h5"))
    pb_expr_dict = {}
    pb_meta_rows = []
    cell_mats = []
    cell_meta_rows = []

    p = model.params
    sig_genes = set(p.longevity_up + p.longevity_down + p.senbarrier_genes + p.escape_genes)

    for fp in h5s:
        parts = fp.name.split("_")
        gsm, donor, pop = parts[0], parts[1], parts[2]
        pop_map = {
            "popA": (0, "PopA_CD19pCD138n_EarlySLPC"),
            "popB": (1, "PopB_CD19pCD138p_MatureSLPC"),
            "popD": (2, "PopD_CD19nCD138p_TrueLLPC"),
        }
        stage_idx, pop_label = pop_map.get(pop, (-1, pop))
        ad = sc.read_10x_h5(fp)
        ad.var_names_make_unique()
        mt_mask = ad.var_names.str.startswith("MT-")
        counts_per_cell = np.asarray(ad.X.sum(axis=1)).ravel()
        genes_per_cell = np.asarray((ad.X > 0).sum(axis=1)).ravel()
        mt_counts = np.asarray(ad[:, mt_mask].X.sum(axis=1)).ravel()
        mt_pct = mt_counts / np.maximum(counts_per_cell, 1.0)
        keep = (genes_per_cell >= 400) & (mt_pct < 0.20)
        ad = ad[keep].copy()

        pb_sum = np.asarray(ad.X.sum(axis=0)).ravel()
        sample_key = f"{donor}_{pop}"
        pb_expr_dict[sample_key] = pd.Series(pb_sum, index=ad.var_names)
        pb_meta_rows.append({
            "sample_id": sample_key,
            "gsm": gsm,
            "donor": donor,
            "pop": pop,
            "pop_stage": stage_idx,
            "pop_label": pop_label,
            "n_cells_qc": int(ad.n_obs),
            "median_genes": float(np.median(genes_per_cell[keep])),
            "median_mt_pct": float(np.median(mt_pct[keep])),
        })

        rng = np.random.default_rng(42)
        n_sub = min(500, ad.n_obs)
        idx_sub = rng.choice(ad.n_obs, size=n_sub, replace=False)
        ad_sub = ad[idx_sub].copy()
        sc.pp.normalize_total(ad_sub, target_sum=1e4)
        sc.pp.log1p(ad_sub)
        cids = [f"{sample_key}_{i}" for i in range(n_sub)]
        mat_df = pd.DataFrame(
            ad_sub.X.toarray().T if hasattr(ad_sub.X, "toarray") else ad_sub.X.T,
            index=ad_sub.var_names,
            columns=cids,
        )
        cell_mats.append(mat_df)
        for cid, mp in zip(cids, mt_pct[keep][idx_sub]):
            cell_meta_rows.append({
                "cell_id": cid, "donor": donor, "pop": pop,
                "pop_stage": stage_idx, "pop_label": pop_label, "mt_pct": float(mp),
            })

    # Pseudobulk scoring across all 15 donor x pop samples
    pb_df = pd.DataFrame(pb_expr_dict).fillna(0.0)
    pb_log = log2_cpm(pb_df)
    pb_meta = pd.DataFrame(pb_meta_rows).set_index("sample_id")
    pb_scores = model.score(pb_log, include_benchmarks=True)
    pb_scores["glti_rho"] = compute_gene_length_imbalance(pb_log)
    pb_scores["tx_entropy"] = compute_transcriptional_entropy(pb_log)
    pb_full = pb_meta.join(pb_scores)
    pb_full.to_csv(RES_DIR / "gse230705_pseudobulk_pcclock_scores.csv")

    # Joint single-cell scoring across ALL 15 donor x pop subsets on one unified scale
    mat_all = pd.concat(cell_mats, axis=1)
    expr_genes = mat_all.index[(mat_all > 0).mean(axis=1) >= 0.02]
    keep_g = expr_genes.union(mat_all.index.intersection(list(sig_genes)))
    mat_all = mat_all.loc[keep_g]
    sc_scores = model.score(mat_all, include_benchmarks=True)
    sc_scores["tx_entropy"] = compute_transcriptional_entropy(mat_all, top_n=1000)
    cmeta = pd.DataFrame(cell_meta_rows).set_index("cell_id")
    sc_all = cmeta.join(sc_scores)
    sc_all.to_csv(POOL_ROOT / "gse230705_singlecell_pcclock_scores.csv.gz")

    print(f"  GSE230705 pseudobulk: {pb_full.shape}, single cells scored: {len(sc_all)}")
    print("\n  --- GSE230705 Pseudobulk Summary (popA -> popB -> popD True LLPC) ---")
    cols_show = ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Bench_SenMayo", "Bench_CellAge", "Bench_Fridman", "Bench_AntiProlif", "glti_rho", "tx_entropy"]
    print(pb_full.groupby("pop_label")[cols_show].mean().round(4).to_string())

    # Paired PopD vs PopA tests
    popA = pb_full[pb_full["pop"] == "popA"].sort_values("donor")
    popD = pb_full[pb_full["pop"] == "popD"].sort_values("donor")
    print("\n  --- GSE230705 Single-Cell Mann-Whitney PopD (True LLPC) vs PopA (Early SLPC) ---")
    scA = sc_all[sc_all["pop"] == "popA"]
    scD = sc_all[sc_all["pop"] == "popD"]
    for c in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "Bench_SenMayo", "Bench_CellAge", "Bench_Fridman", "Bench_AntiProlif", "tx_entropy"]:
        u, pv = mannwhitneyu(scD[c].dropna(), scA[c].dropna())
        diff = scD[c].mean() - scA[c].mean()
        sd_pool = np.sqrt(0.5 * (scD[c].var() + scA[c].var())) + 1e-9
        d_cohen = diff / sd_pool
        print(f"    {c:18s}: PopA={scA[c].mean():+.4f} -> PopD={scD[c].mean():+.4f} | Cohen_d={d_cohen:+.3f} | p={pv:.2e}")
    return pb_full, sc_all


def main():
    age_drift_genes, df_age = extract_age_drift_genes_gse120221()
    expr175, clin175 = load_gse175384()

    # Training subset: strictly 41 normal healthy sorted PC subsets + 6 MGUS pre-transformation preservation anchor
    normal_mask = clin175["char_diagnosis"] == "Healthy adult"
    normal_cols = clin175.index[normal_mask]
    normal_expr = expr175[normal_cols]
    normal_stage = clin175.loc[normal_cols, "stage_num"]
    bm_llpc_mask = clin175.loc[normal_cols, "stage_num"].isin([4, 5])  # CD19- BM LLPC (n=12)
    bm_slpc_mask = clin175.loc[normal_cols, "stage_num"].isin([2, 3])  # CD19+ BM SLPC (n=13)
    mgus_cols = clin175.index[clin175["char_diagnosis"] == "MGUS"]
    mgus_expr = expr175[mgus_cols]

    print("\n=== 3. Fitting Orthogonal PC-Clock (ZERO MM/Survival Leakage) ===", flush=True)
    model = PCClockModel()
    model, cand_df = model.fit(
        normal_expr=normal_expr,
        normal_stage=normal_stage,
        bm_llpc_mask=bm_llpc_mask,
        bm_slpc_mask=bm_slpc_mask,
        mgus_expr=mgus_expr,
        ref_extra_expr=mgus_expr,
        age_drift_genes=age_drift_genes,
    )
    p = model.params
    p.save(RES_DIR / "pcclock_params_v1.json")
    print(f"  LOCKED MODULES: Longevity_UP={len(p.longevity_up)}, Longevity_DOWN={len(p.longevity_down)}, SenBarrier={len(p.senbarrier_genes)}, Escape={len(p.escape_genes)}")
    print(f"  GS Projection Betas: beta(Sen|Long)={p.gs_beta_sen_on_long:+.4f}, beta(Esc|Long)={p.gs_beta_esc_on_long:+.4f}, beta(Esc|Sen)={p.gs_beta_esc_on_sen:+.4f}")
    print(f"  Top 15 PC-Longevity UP genes  : {p.longevity_up[:15]}")
    print(f"  Top 15 PC-Longevity DOWN genes: {p.longevity_down[:15]}")
    print(f"  Sample PC-SenBarrier genes    : {p.senbarrier_genes[:20]}")

    # Save Table S1: complete locked gene modules
    mod_rows = []
    for g in p.longevity_up:
        mod_rows.append({"module": "PC_Longevity_UP", "gene": g, "weight": p.longevity_weights[g]})
    for g in p.longevity_down:
        mod_rows.append({"module": "PC_Longevity_DOWN", "gene": g, "weight": p.longevity_weights[g]})
    for g in p.senbarrier_genes:
        mod_rows.append({"module": "PC_SenBarrier", "gene": g, "weight": 1.0})
    for g in p.escape_genes:
        mod_rows.append({"module": "PC_Escape", "gene": g, "weight": 1.0})
    pd.DataFrame(mod_rows).to_csv(RES_DIR / "table_s1_pcclock_gene_modules.csv", index=False)

    # Score full GSE175384 (including held-out AL n=32 and MM n=32!)
    scores175 = model.score(expr175, include_benchmarks=True)
    scores175["glti_rho"] = compute_gene_length_imbalance(expr175)
    scores175["tx_entropy"] = compute_transcriptional_entropy(expr175)
    full175 = clin175[["Sample_title", "char_diagnosis", "stage_num", "stage_label"]].join(scores175)
    full175.to_csv(RES_DIR / "gse175384_pcclock_scores.csv")

    print("\n=== GSE175384 Stage-by-Stage Scores (0_PB -> 5_DeepLLPC -> 6_MGUS -> 7_AL -> 8_MM) ===")
    cols = ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Bench_SenMayo", "Bench_CellAge", "Bench_Fridman", "Bench_AntiProlif", "glti_rho", "tx_entropy"]
    print(full175.groupby("stage_label")[cols].mean().round(4).to_string())

    # Check monotonicity across healthy stages 0..5 & false-positive senescence benchmark on healthy Deep LLPCs
    ha = full175[full175["char_diagnosis"] == "Healthy adult"]
    rho_long, p_long = spearmanr(ha["stage_num"], ha["PC_Longevity"])
    rho_sen_orth, p_sen_orth = spearmanr(ha["PC_Longevity"], ha["PC_SenBarrier"])
    print(f"\n  Healthy 6-stage monotonicity: PC_Longevity rho={rho_long:.4f} (p={p_long:.2e})")
    print(f"  Orthogonality on Healthy PCs: corr(PC_Longevity, PC_SenBarrier)={rho_sen_orth:.4f} (p={p_sen_orth:.3f})")

    # Benchmark: What fraction of Healthy Deep LLPCs (Stage 4-5) exceed the MGUS/Cohort 50th percentile (false senescence)?
    bench_rows = []
    ha_llpc = ha[ha["stage_num"].isin([4, 5])]
    ha_slpc = ha[ha["stage_num"].isin([0, 1, 2, 3])]
    for metric in ["Bench_AntiProlif", "Bench_Fridman", "Bench_CellAge", "Bench_SenMayo", "raw_senbarrier", "PC_SenBarrier"]:
        r_with_long, p_wl = spearmanr(ha["PC_Longevity"], ha[metric])
        # Effect size: how strongly does metric inflate in normal Deep LLPC vs earlier normal PCs?
        diff = ha_llpc[metric].mean() - ha_slpc[metric].mean()
        cohen_d = diff / (np.sqrt(0.5 * (ha_llpc[metric].var() + ha_slpc[metric].var())) + 1e-9)
        # False-positive rate: normal LLPCs scoring above median of MGUS+MM or 75th percentile of early PCs
        thr = ha_slpc[metric].quantile(0.75)
        fpr = (ha_llpc[metric] > thr).mean()
        bench_rows.append({
            "metric": metric,
            "rho_with_PC_Longevity_in_Healthy": round(float(r_with_long), 4),
            "p_rho": float(p_wl),
            "Cohen_d_NormalLLPC_vs_SLPC_PB": round(float(cohen_d), 4),
            "FPR_NormalLLPC_above_SLPC_Q75": round(float(fpr), 4),
        })
    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(RES_DIR / "table_bench_decoupling_gse175384.csv", index=False)
    print("\n=== BENCHMARK: False-Positive Senescence Inflation in Normal Healthy CD19- LLPCs ===")
    print(df_bench.to_string(index=False))

    # Independent validation on GSE230705 (Duan Cell Reports 2023)
    validate_gse230705_singlecell(model)
    print("\nDONE 03_wp1_train_and_llpc_validation.py", flush=True)


if __name__ == "__main__":
    main()
