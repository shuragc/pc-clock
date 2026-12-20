#!/usr/bin/env python3
"""WP4 & Ablation Control #4: Bulk Precursor Progression, Multi-Center NDMM Prognosis,
APEX Bortezomib RCT Response, and CLL Cross-Disease Negative Control using FROZEN PC-Clock.
"""
import gzip
import os
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, kruskal, wilcoxon
from sklearn.metrics import roc_auc_score
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from lifelines.utils import concordance_index

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pcclock.model import PCClockModel, PCClockParams
from pcclock.paths import get_omics_root, get_pool_root
from pcclock.io_utils import (
    log2_cpm,
    load_gpl_mapping,
    parse_geo_series_matrix,
    collapse_probes_to_genes,
    compute_gene_length_imbalance,
    compute_transcriptional_entropy,
)

OMICS_ROOT = get_omics_root()
RES_DIR = PROJECT_ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def score_geo_bulk(gse: str, model: PCClockModel, matrix_glob: str = "*series_matrix*.gz"):
    p = OMICS_ROOT / gse
    mats = sorted(p.rglob(matrix_glob))
    if not mats:
        raise FileNotFoundError(f"No series_matrix found for {gse} in {p}")
    expr_raw, meta, gpl_id = parse_geo_series_matrix(mats[0])
    # Check if already gene symbols (e.g., GSE136337 GPL27143)
    if gpl_id.upper() == "GPL27143" or (len(expr_raw) and str(expr_raw.index[0]) == "A1BG"):
        expr = expr_raw.groupby(level=0).mean()
    else:
        p2s = load_gpl_mapping(gpl_id)
        expr = collapse_probes_to_genes(expr_raw, p2s)
    scores = model.score(expr, include_benchmarks=True)
    scores["glti_rho"] = compute_gene_length_imbalance(expr)
    scores["tx_entropy"] = compute_transcriptional_entropy(expr)
    meta = meta.set_index("gsm").loc[scores.index]
    return meta.join(scores), expr, gpl_id


def run_gse117847_smm_progression(model: PCClockModel):
    print("\n=== 1. GSE117847: Longitudinal Paired Non-Progressed SMM (12) vs Progressed SMM (10) vs Active MM (10) ===", flush=True)
    df, _, gpl = score_geo_bulk("GSE117847", model)
    df["group"] = df["patient_diagnosis"].map({
        "non-progressed SMM": "NP_SMM",
        "progressed SMM": "P_SMM",
        "active MM": "Paired_MM",
    }).fillna(df["patient_diagnosis"])
    # Extract pair ID for paired SMM->MM comparison
    df["pair_id"] = df["title"].str.extract(r"sample\s+(\d+)", expand=False)
    df.to_csv(RES_DIR / "gse117847_smm_progression_pcclock.csv")

    print(df.groupby("group")[["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Bench_SWOG4", "Bench_GEP70", "Bench_SenMayo"]].mean().loc[["NP_SMM", "P_SMM", "Paired_MM"]].round(4).to_string())

    # AUROC predicting SMM progression at baseline diagnosis (P_SMM vs NP_SMM)
    smm = df[df["group"].isin(["NP_SMM", "P_SMM"])].copy()
    y = (smm["group"] == "P_SMM").astype(int).values
    print("\n  Baseline SMM Progression Discrimination (P_SMM n=10 vs NP_SMM n=12):")
    auc_rows = []
    for col, sign in [
        ("PC_Escape", 1), ("SEI", 1), ("PC_SenBarrier", -1), ("PC_Longevity", -1),
        ("Bench_SWOG4", 1), ("Bench_GEP70", 1), ("Bench_CIN70", 1), ("Bench_SenMayo", -1),
    ]:
        v = smm[col].values * sign
        auc = roc_auc_score(y, v)
        u, pv = mannwhitneyu(smm.loc[y == 1, col], smm.loc[y == 0, col])
        auc_rows.append({"metric": col, "direction": "+" if sign > 0 else "-", "AUROC": round(float(auc), 4), "MW_p": float(pv), "mean_NP": round(float(smm.loc[y == 0, col].mean()), 4), "mean_P": round(float(smm.loc[y == 1, col].mean()), 4)})
        print(f"    {col:16s} ({'+' if sign>0 else '-'}): AUROC={auc:.4f}, p={pv:.4f} (NP={smm.loc[y==0,col].mean():+.3f} vs P={smm.loc[y==1,col].mean():+.3f})")
    pd.DataFrame(auc_rows).to_csv(RES_DIR / "table_gse117847_smm_auroc.csv", index=False)


def run_precursor_bulk_series(model: PCClockModel):
    print("\n=== 2. Bulk Precursor Series: GSE5900 (n=78), GSE6477 (n=162), GSE47552 (n=99) ===", flush=True)
    # GSE5900
    try:
        df59, _, _ = score_geo_bulk("GSE5900", model)
        def map59(s):
            sl = str(s).lower()
            if "healthy" in sl: return "Normal_PC"
            if "mgus" in sl: return "MGUS"
            if "smoldering" in sl: return "SMM"
            return "Other"
        df59["stage"] = df59["source_name"].map(map59)
        df59.to_csv(RES_DIR / "gse5900_pcclock.csv")
        print("  [GSE5900] Normal_PC -> MGUS -> SMM:")
        print(df59.groupby("stage")[["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Bench_SenMayo"]].mean().reindex(["Normal_PC", "MGUS", "SMM"]).round(4).to_string())
    except Exception as e:
        print(f"  [WARN] GSE5900 skipped temporarily ({e})")

    # GSE6477
    df64, _, _ = score_geo_bulk("GSE6477", model)
    def map64(s):
        sl = str(s).lower()
        if "normal" in sl: return "Normal_PC"
        if "mgus" in sl: return "MGUS"
        if "smoldering" in sl: return "SMM"
        if "newly diagnosed" in sl: return "NDMM"
        if "relapsed" in sl: return "RRMM"
        return "Other"
    df64["stage"] = df64["source_name"].map(map64)
    df64.to_csv(RES_DIR / "gse6477_pcclock.csv")
    print("\n  [GSE6477] Normal_PC -> MGUS -> SMM -> NDMM -> RRMM:")
    print(df64.groupby("stage")[["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Bench_SenMayo", "Bench_GEP70"]].mean().reindex(["Normal_PC", "MGUS", "SMM", "NDMM", "RRMM"]).round(4).to_string())
    # Ploidy comparison inside GSE6477 NDMM
    if "char_0" in df64.columns:
        nd = df64[df64["stage"] == "NDMM"]
        print("  [GSE6477 NDMM Ploidy]:")
        print(nd.groupby("char_0")[["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI"]].mean().round(4).to_string())

    # GSE47552
    df47, _, _ = score_geo_bulk("GSE47552", model)
    def map47(s):
        sl = str(s).lower()
        if "healthy" in sl or "normal" in sl: return "Normal_PC"
        if "mgus" in sl: return "MGUS"
        if "smm" in sl or "smoldering" in sl: return "SMM"
        if "mm" in sl or "myeloma" in sl: return "NDMM"
        return "Other"
    df47["stage"] = df47["source_name"].map(map47)
    df47.to_csv(RES_DIR / "gse47552_pcclock.csv")
    print("\n  [GSE47552] Normal_PC -> MGUS -> SMM -> NDMM:")
    print(df47.groupby("stage")[["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Bench_SenMayo"]].mean().reindex(["Normal_PC", "MGUS", "SMM", "NDMM"]).round(4).to_string())


def run_gse136337_uams_survival(model: PCClockModel):
    print("\n=== 3. GSE136337 (UAMS n=426): Multivariable OS/PFS, R-ISS, GEP70, 7 UAMS Subtypes & Cytogenetics ===", flush=True)
    df, _, _ = score_geo_bulk("GSE136337", model)
    # Parse numeric survival & clinical fields
    df["os_months"] = pd.to_numeric(df.get("monthsos", df.get("monthsos.ar")), errors="coerce")
    # censos.ar == TRUE means censored (alive), FALSE means death event! Double-check with datedeath!
    if "datedeath" in df.columns:
        df["os_event"] = (df["datedeath"].astype(str).str.strip() != ".").astype(int)
    else:
        df["os_event"] = (df["censos.ar"].astype(str).str.upper() == "FALSE").astype(int)

    df["pfs_months"] = pd.to_numeric(df.get("monthspfs", df.get("monthspfs.ar")), errors="coerce")
    df["pfs_event"] = (df["censpfs.ar"].astype(str).str.upper() == "FALSE").astype(int)
    df["age"] = pd.to_numeric(df.get("ageatsampledate"), errors="coerce")
    df["riss"] = pd.to_numeric(df.get("issr"), errors="coerce")
    df["iss_num"] = df.get("iss", pd.Series("", index=df.index)).map({"I": 1, "II": 2, "III": 3})
    df["gep70_hr"] = (df.get("gep_highrisk", pd.Series("", index=df.index)).astype(str).str.upper() == "TRUE").astype(int)
    df["purity"] = pd.to_numeric(df.get("cd138_post_sort"), errors="coerce")
    for col_src, col_dst in [
        ("del17pclinicalfish", "del17p"), ("x1qpluscyto", "gain1q"),
        ("del1pcyto", "del1p"), ("myc_8q24cyto", "myc_8q24"),
        ("t_4_14clinicalfish", "t4_14"), ("t_11_14clinicalfish", "t11_14"),
        ("hyperdiploidcyto", "hyperdiploid"),
    ]:
        if col_src in df.columns:
            df[col_dst] = (df[col_src].astype(str).str.upper() == "TRUE").astype(int)

    # Assign UAMS 7 molecular subtype
    sub_map = [("uams.cd1", "CD-1_t11_14"), ("uams.cd2", "CD-2_t11_14_CD20"), ("uams.hy", "HY_Hyperdiploid"),
               ("uams.lb", "LB_LowBone"), ("uams.mf", "MF_t14_16"), ("uams.ms", "MS_t4_14"), ("uams.pr", "PR_Prolif")]
    uams_sub = pd.Series("Other", index=df.index)
    for col, lbl in sub_map:
        if col in df.columns:
            uams_sub[df[col].astype(str).str.upper() == "TRUE"] = lbl
    df["uams_subtype"] = uams_sub

    # Re-assign within-cohort biological quadrant states cleanly for bulk array platform
    t_esc_hi = df["PC_Escape"].quantile(0.75)
    t_esc_med = df["PC_Escape"].median()
    t_sen_med = df["PC_SenBarrier"].median()
    df["Cohort_State"] = np.where(
        df["PC_Escape"] >= t_esc_hi, "Q4_Catastrophic_Escape",
        np.where((df["PC_Escape"] >= t_esc_med) & (df["PC_SenBarrier"] < t_sen_med), "Q3_Escape_Borderline",
                 np.where(df["PC_SenBarrier"] >= t_sen_med, "Q2_OIS_Firewall", "Q1_Quiescent_LLPC"))
    )
    df.to_csv(RES_DIR / "gse136337_uams_pcclock.csv")

    print(f"  N={len(df)} | OS events={df['os_event'].sum()} | PFS events={df['pfs_event'].sum()}")
    # Age independence check!
    r_age_l, p_age_l = spearmanr(df["age"].dropna(), df.loc[df["age"].notna(), "PC_Longevity"])
    r_age_s, p_age_s = spearmanr(df["age"].dropna(), df.loc[df["age"].notna(), "PC_SenBarrier"])
    r_age_e, p_age_e = spearmanr(df["age"].dropna(), df.loc[df["age"].notna(), "PC_Escape"])
    print(f"  Chronological Age Independence: r(age,Long)={r_age_l:+.3f}(p={p_age_l:.3f}), r(age,Sen)={r_age_s:+.3f}(p={p_age_s:.3f}), r(age,Esc)={r_age_e:+.3f}(p={p_age_e:.3f})")

    # Subtype landscape!
    print("\n  --- GSE136337 PC-Clock by 7 UAMS Molecular Subtypes ---")
    sub_tab = df.groupby("uams_subtype")[["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Expr_MCL1", "Expr_BCL2", "Expr_TNFRSF17", "Path_UPR", "gep70_hr"]].mean()
    sub_tab["n"] = df.groupby("uams_subtype").size()
    sub_tab.to_csv(RES_DIR / "table_gse136337_uams_subtypes.csv")
    print(sub_tab.round(3).to_string())

    # Cox models: Univariate & Multivariable (OS & PFS)
    cox_rows = []
    for ep_name, tcol, ecol in [("OS", "os_months", "os_event"), ("PFS", "pfs_months", "pfs_event")]:
        sub = df.dropna(subset=[tcol, ecol]).copy()
        sub = sub[sub[tcol] > 0]
        # Standardize predictors to 1-SD for comparable HR
        for pred in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Bench_GEP70", "Bench_SenMayo"]:
            d = sub[[tcol, ecol, pred]].dropna().copy()
            d[pred] = (d[pred] - d[pred].mean()) / d[pred].std()
            cph = CoxPHFitter()
            cph.fit(d, duration_col=tcol, event_col=ecol)
            s = cph.summary.loc[pred]
            ci = concordance_index(d[tcol], -cph.predict_partial_hazard(d), d[ecol])
            cox_rows.append({
                "cohort": "GSE136337", "endpoint": ep_name, "model": "Univariate",
                "predictor": pred, "n": len(d), "events": int(d[ecol].sum()),
                "HR": float(s["exp(coef)"]), "CI_low": float(s["exp(coef) lower 95%"]),
                "CI_high": float(s["exp(coef) upper 95%"]), "p": float(s["p"]), "C_index": float(ci),
            })

        # Multivariable 1: PC_Longevity + PC_SenBarrier + PC_Escape + Age + R-ISS + del17p + gain1q
        mv_cols = [tcol, ecol, "PC_Longevity", "PC_SenBarrier", "PC_Escape", "age", "riss", "del17p", "gain1q"]
        d_mv = sub[mv_cols].dropna().copy()
        for c in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "age"]:
            d_mv[c] = (d_mv[c] - d_mv[c].mean()) / d_mv[c].std()
        cph_mv = CoxPHFitter()
        cph_mv.fit(d_mv, duration_col=tcol, event_col=ecol)
        ci_mv = concordance_index(d_mv[tcol], -cph_mv.predict_partial_hazard(d_mv), d_mv[ecol])
        # Base clinical model (Age + R-ISS + del17p + gain1q)
        cph_base = CoxPHFitter()
        cph_base.fit(d_mv[[tcol, ecol, "age", "riss", "del17p", "gain1q"]], duration_col=tcol, event_col=ecol)
        ci_base = concordance_index(d_mv[tcol], -cph_base.predict_partial_hazard(d_mv), d_mv[ecol])
        print(f"\n  [GSE136337 {ep_name} Multivariable] Base(Age+RISS+del17p+1q) C-index={ci_base:.4f} -> +PC-Clock C-index={ci_mv:.4f} (delta={ci_mv-ci_base:+.4f})")
        for pred in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "age", "riss", "del17p", "gain1q"]:
            s = cph_mv.summary.loc[pred]
            print(f"    {pred:16s}: HR={s['exp(coef)']:.3f} ({s['exp(coef) lower 95%']:.3f}-{s['exp(coef) upper 95%']:.3f}), p={s['p']:.2e}")
            cox_rows.append({
                "cohort": "GSE136337", "endpoint": ep_name, "model": "Multivar_RISS_Cyto",
                "predictor": pred, "n": len(d_mv), "events": int(d_mv[ecol].sum()),
                "HR": float(s["exp(coef)"]), "CI_low": float(s["exp(coef) lower 95%"]),
                "CI_high": float(s["exp(coef) upper 95%"]), "p": float(s["p"]), "C_index": float(ci_mv),
            })

        # Multivariable 2: SEI + R-ISS + Age + Clinical GEP70_HR + Purity
        mv2_cols = [tcol, ecol, "SEI", "PC_Longevity", "age", "riss", "gep70_hr", "purity"]
        d_mv2 = sub[mv2_cols].dropna().copy()
        for c in ["SEI", "PC_Longevity", "age", "purity"]:
            d_mv2[c] = (d_mv2[c] - d_mv2[c].mean()) / d_mv2[c].std()
        cph_mv2 = CoxPHFitter()
        cph_mv2.fit(d_mv2, duration_col=tcol, event_col=ecol)
        ci_mv2 = concordance_index(d_mv2[tcol], -cph_mv2.predict_partial_hazard(d_mv2), d_mv2[ecol])
        cph_gep = CoxPHFitter()
        cph_gep.fit(d_mv2[[tcol, ecol, "age", "riss", "gep70_hr", "purity"]], duration_col=tcol, event_col=ecol)
        ci_gep = concordance_index(d_mv2[tcol], -cph_gep.predict_partial_hazard(d_mv2), d_mv2[ecol])
        print(f"  [GSE136337 {ep_name} +GEP70+Purity] Base(Age+RISS+GEP70+Purity) C-index={ci_gep:.4f} -> +PC-Clock C-index={ci_mv2:.4f} (delta={ci_mv2-ci_gep:+.4f})")
        for pred in ["SEI", "PC_Longevity", "gep70_hr", "riss", "purity"]:
            s = cph_mv2.summary.loc[pred]
            print(f"    {pred:16s}: HR={s['exp(coef)']:.3f} ({s['exp(coef) lower 95%']:.3f}-{s['exp(coef) upper 95%']:.3f}), p={s['p']:.2e}")
            cox_rows.append({
                "cohort": "GSE136337", "endpoint": ep_name, "model": "Multivar_GEP70_Purity",
                "predictor": pred, "n": len(d_mv2), "events": int(d_mv2[ecol].sum()),
                "HR": float(s["exp(coef)"]), "CI_low": float(s["exp(coef) lower 95%"]),
                "CI_high": float(s["exp(coef) upper 95%"]), "p": float(s["p"]), "C_index": float(ci_mv2),
            })

        # 4-State Logrank test
        lr = multivariate_logrank_test(sub[tcol], sub["Cohort_State"], sub[ecol])
        print(f"  [GSE136337 {ep_name} 4-State Log-Rank]: chi2={lr.test_statistic:.2f}, p={lr.p_value:.2e}")

    pd.DataFrame(cox_rows).to_csv(RES_DIR / "table_gse136337_cox_models.csv", index=False)


def run_gse24080_and_gse116324(model: PCClockModel):
    print("\n=== 4. GSE24080 (UAMS n=559) & GSE116324 (PADIMAC RNA-seq) ===", flush=True)
    df24, _, _ = score_geo_bulk("GSE24080", model)
    # Extract age, 24m EFS and 24m OS milestone columns
    age_col = [c for c in df24.columns if c.startswith("age")][0]
    efs_col = [c for c in df24.columns if "efs" in c.lower()][0]
    os_col = [c for c in df24.columns if "os_milestone" in c.lower() or c.startswith("os_")][0]
    df24["age_num"] = pd.to_numeric(df24[age_col], errors="coerce")
    df24["efs24_event"] = pd.to_numeric(df24[efs_col].astype(str).str.extract(r"(\d+)$", expand=False), errors="coerce")
    df24["os24_event"] = pd.to_numeric(df24[os_col].astype(str).str.extract(r"(\d+)$", expand=False), errors="coerce")
    df24.to_csv(RES_DIR / "gse24080_pcclock.csv")
    r_al, p_al = spearmanr(df24["age_num"].dropna(), df24.loc[df24["age_num"].notna(), "PC_Longevity"])
    print(f"  [GSE24080 n={len(df24)}] Age independence r(age, PC_Longevity)={r_al:+.3f} (p={p_al:.3f})")
    for ev_name, col in [("EFS_24m", "efs24_event"), ("OS_24m", "os24_event")]:
        sub = df24.dropna(subset=[col])
        y = sub[col].astype(int).values
        for pred in ["PC_Escape", "SEI", "PC_SenBarrier", "PC_Longevity", "Bench_GEP70"]:
            auc = roc_auc_score(y, sub[pred].values)
            print(f"    GSE24080 {ev_name} | {pred:16s}: AUROC={auc:.4f}")

    # GSE116324 PADIMAC RNA-seq
    cnt116 = pd.read_csv(OMICS_ROOT / "GSE116324" / "测序数据" / "GSE116324_padimacRnaSeq.csv.gz", index_col=0)
    clin116 = pd.read_csv(OMICS_ROOT / "GSE116324" / "非测序数据" / "GSE116324_GEO_clinical_table.tsv", sep="\t")
    # Map Ensembl IDs to HGNC symbols if index is ENSG...
    if str(cnt116.index[0]).startswith("ENSG"):
        from pcclock.io_utils import load_grch38_gene_annotations
        ann = load_grch38_gene_annotations().drop_duplicates("ensembl_id")
        ens2sym = dict(zip(ann["ensembl_id"], ann["hgnc_symbol"]))
        cnt116["_sym"] = [ens2sym.get(str(i).split(".")[0], "") for i in cnt116.index]
        cnt116 = cnt116[cnt116["_sym"].str.len() > 0].groupby("_sym").sum()
    common = [c for c in cnt116.columns if c in set(clin116["Sample_title"])]
    if len(common) >= 20:
        expr116 = log2_cpm(cnt116[common].groupby(level=0).sum())
        sc116 = model.score(expr116, include_benchmarks=True)
        sc116 = clin116.set_index("Sample_title").loc[common].join(sc116)
        sc116.to_csv(RES_DIR / "gse116324_padimac_pcclock.csv")
        show_cols = [c for c in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Path_UPR", "Expr_MCL1", "Expr_BCL2"] if c in sc116.columns]
        print(f"\n  [GSE116324 PADIMAC n={len(sc116)}] Bortezomib group summary:")
        print(sc116.groupby("char_bortezomib_response")[show_cols].mean().round(4).to_string())


def run_gse9782_apex_rct(model: PCClockModel):
    print("\n=== 5. GSE9782 (APEX RCT n=264: Bortezomib PS341 n=188 vs Dex n=76) ===", flush=True)
    # Parse GSE9782-GPL96 manually for ragged key=value characteristics!
    mat_path = OMICS_ROOT / "GSE9782" / "测序数据" / "GSE9782-GPL96_series_matrix.txt.gz"
    gsms, titles = [], []
    per_sample_kv = None
    table_lines = []
    in_tbl = False
    with gzip.open(mat_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!Sample_geo_accession"):
                gsms = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                per_sample_kv = [{} for _ in gsms]
            elif line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1") and per_sample_kv is not None:
                vals = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                for i, v in enumerate(vals[:len(per_sample_kv)]):
                    if " = " in v:
                        k, val = v.split(" = ", 1)
                        per_sample_kv[i][k.strip()] = val.strip()
                    elif "=" in v:
                        k, val = v.split("=", 1)
                        per_sample_kv[i][k.strip()] = val.strip()
            elif line.startswith("!series_matrix_table_begin"):
                in_tbl = True
                continue
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_tbl:
                table_lines.append(line)

    from io import StringIO
    expr_raw = pd.read_csv(StringIO("".join(table_lines)), sep="\t", index_col=0)
    expr_raw.index = expr_raw.index.astype(str).str.strip('"')
    expr_raw.columns = [str(c).strip('"') for c in expr_raw.columns]
    vals = expr_raw.to_numpy(dtype=np.float64)
    if np.nanpercentile(vals, 99) > 50:
        expr_raw = pd.DataFrame(np.log2(np.clip(vals, 0, None) + 1.0), index=expr_raw.index, columns=expr_raw.columns)
    expr = collapse_probes_to_genes(expr_raw, load_gpl_mapping("GPL96"))
    scores = model.score(expr, include_benchmarks=True)

    meta = pd.DataFrame(per_sample_kv, index=gsms)
    meta["title"] = titles
    df = meta.loc[scores.index].join(scores)
    df["age"] = pd.to_numeric(df.get("Age_at_Randomization"), errors="coerce")
    df["pfs_days"] = pd.to_numeric(df.get("PGx_Days_To_Progression"), errors="coerce")
    df["pfs_event"] = pd.to_numeric(df.get("PGx_Progression(0=No,1=Yes)"), errors="coerce")
    df["os_event"] = pd.to_numeric(df.get("Did_Patient_Die(0=No,1=Yes)"), errors="coerce")
    df["os_days"] = pd.to_numeric(df.get("Days_Survived_From_Randomization"), errors="coerce")
    df["is_responder"] = df.get("PGx_Responder").map({"R": 1, "NR": 0})
    df.to_csv(RES_DIR / "gse9782_apex_rct_pcclock.csv")

    print(f"  GSE9782 n={len(df)} | arms={df['treatment'].value_counts().to_dict()} | TC_Class={df.get('TC_Class_2006', pd.Series()).value_counts().to_dict()}")
    apex_rows = []
    for arm in ["PS341", "Dex"]:
        sub = df[(df["treatment"] == arm) & (df["is_responder"].notna())]
        print(f"\n  [APEX Arm={arm}, n={len(sub)}, Responders={int(sub['is_responder'].sum())}]")
        for col in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Path_UPR", "Expr_MCL1", "Expr_BCL2"]:
            r_vals = sub.loc[sub["is_responder"] == 1, col].dropna()
            nr_vals = sub.loc[sub["is_responder"] == 0, col].dropna()
            u, pv = mannwhitneyu(r_vals, nr_vals)
            auc = roc_auc_score(sub["is_responder"].astype(int), sub[col])
            print(f"    Resp {col:14s}: R={r_vals.mean():+.3f} vs NR={nr_vals.mean():+.3f} | AUROC={auc:.3f} | p={pv:.4f}")
            apex_rows.append({"arm": arm, "endpoint": "Response", "metric": col, "n": len(sub), "stat": auc, "p": pv})
        for ep, tcol, ecol in [("PFS", "pfs_days", "pfs_event"), ("OS", "os_days", "os_event")]:
            sub_s = df[(df["treatment"] == arm)].dropna(subset=[tcol, ecol]).copy()
            sub_s = sub_s[sub_s[tcol] > 0]
            if len(sub_s) < 20:
                continue
            for col in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI"]:
                d = sub_s[[tcol, ecol, col]].copy()
                d[col] = (d[col] - d[col].mean()) / max(d[col].std(), 1e-6)
                cph = CoxPHFitter().fit(d, duration_col=tcol, event_col=ecol)
                s = cph.summary.loc[col]
                print(f"    {ep:3s} Cox {col:13s}: HR={s['exp(coef)']:.3f} ({s['exp(coef) lower 95%']:.3f}-{s['exp(coef) upper 95%']:.3f}), p={s['p']:.4f} (n={len(d)}, ev={int(d[ecol].sum())})")
                apex_rows.append({"arm": arm, "endpoint": ep, "metric": col, "n": len(d), "stat": float(s["exp(coef)"]), "p": float(s["p"])})
    pd.DataFrame(apex_rows).to_csv(RES_DIR / "table_gse9782_apex_rct_stats.csv", index=False)


def run_cll_negative_control(model: PCClockModel):
    print("\n=== 6. Ablation Control #4: CLLmap (n=603 RNA-seq) Cross-Disease Negative Control ===", flush=True)
    cll_dir = OMICS_ROOT / "CLL-1100 project"
    tpm_path = cll_dir / "测序数据" / "cllmap_rnaseq_tpms_full.tsv.gz"
    clin_path = cll_dir / "非测序数据" / "cbioportal_cll_broad_2022_clinical_patient.tsv"
    if not tpm_path.exists():
        print("  [SKIP] CLLmap TPM not found")
        return
    tpm = pd.read_csv(tpm_path, sep="\t", index_col=0)
    # First column may be Description/symbol; check!
    if tpm.dtypes.iloc[0] == object:
        sym_col = tpm.columns[0]
        tpm = tpm.set_index(sym_col)
    tpm = tpm.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    tpm = tpm.groupby(level=0).mean()
    expr = pd.DataFrame(np.log2(np.clip(tpm.to_numpy(dtype=np.float64), 0, None) + 1.0), index=tpm.index, columns=tpm.columns)
    scores = model.score(expr, include_benchmarks=True)
    scores.to_csv(RES_DIR / "cllmap_negative_control_pcclock.csv")
    print(f"  CLLmap n={len(scores)} | Mean PC_Longevity={scores['PC_Longevity'].mean():+.3f} (vs Healthy BM Deep LLPC=+1.398, MM=+0.257!)")
    print(f"  CLLmap Mean PC_SenBarrier={scores['PC_SenBarrier'].mean():+.3f} | PC_Escape={scores['PC_Escape'].mean():+.3f} | SEI={scores['SEI'].mean():+.3f}")


def main():
    params = PCClockParams.load(RES_DIR / "pcclock_params_v1.json")
    model = PCClockModel(params)
    run_gse117847_smm_progression(model)
    run_precursor_bulk_series(model)
    run_gse136337_uams_survival(model)
    run_gse24080_and_gse116324(model)
    run_gse9782_apex_rct(model)
    run_cll_negative_control(model)
    print("\nDONE 05_wp4_precursor_and_clinical_bulk.py", flush=True)


if __name__ == "__main__":
    main()
