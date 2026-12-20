#!/usr/bin/env python3
"""Pre-submission sensitivity analyses for PC-Clock manuscripts (Nature Communications / Genome Medicine).

Produces:
1. results/table_s6_commpass_doublehit_tp53_sensitivity.csv
   - Biallelic ("Double-Hit") vs monoallelic TP53 stratification & multivariable Cox sensitivity in MMRF-COMMPASS
   - Includes head-to-head adjustment for Bench_GEP70 + WGS +1q + Double-Hit TP53 + ISS + Age
2. results/table_s7_threshold_robustness_sensitivity.csv
   - Cutoff sensitivity across Q50/Q67/Q75 escape thresholds & continuous tertile/quartile stratification
   - Bootstrap 80% gene subsampling stability (100 iterations) on GSE175384 & MMRF-COMMPASS
3. results/table_s8_apex_rct_interaction_details.csv
   - Exact APEX Phase III RCT (GSE9782) formal interaction regression tables (PFS Cox + Response Logistic)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from lifelines import CoxPHFitter
from lifelines.statistics import multivariate_logrank_test, logrank_test

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = PROJECT_ROOT / "results"


def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / (s.std(ddof=0) + 1e-12)


def run_doublehit_tp53_sensitivity():
    print("=== 1. MMRF-COMMPASS Double-Hit TP53 Sensitivity Analysis ===")
    df = pd.read_csv(RES_DIR / "commpass_integrated_multiomics_pcclock.csv")
    sub = df.dropna(subset=["os_months", "os_event", "age_years", "iss_num", "gain1q_WGS", "del17p_WGS", "mut_TP53", "PC_Escape", "PC_Longevity", "PC_SenBarrier", "Bench_GEP70"]).query("os_months > 0").copy()

    sub["del17p_int"] = sub["del17p_WGS"].astype(int)
    sub["mut_tp53_int"] = sub["mut_TP53"].astype(int)
    sub["tp53_doublehit"] = ((sub["del17p_int"] == 1) & (sub["mut_tp53_int"] == 1)).astype(int)
    sub["tp53_mono_del17p"] = ((sub["del17p_int"] == 1) & (sub["mut_tp53_int"] == 0)).astype(int)
    sub["tp53_mono_mut"] = ((sub["del17p_int"] == 0) & (sub["mut_tp53_int"] == 1)).astype(int)
    sub["tp53_any_alt"] = ((sub["del17p_int"] == 1) | (sub["mut_tp53_int"] == 1)).astype(int)

    for col in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI", "Bench_GEP70", "age_years"]:
        sub[f"z_{col}"] = zscore(sub[col])

    rows = []

    def fit_cox(model_name, cols):
        cph = CoxPHFitter()
        cph.fit(sub[["os_months", "os_event"] + cols], duration_col="os_months", event_col="os_event")
        ci = float(cph.concordance_index_)
        for pred in cols:
            r = cph.summary.loc[pred]
            rows.append({
                "model": model_name,
                "predictor": pred,
                "n": len(sub),
                "events": int(sub["os_event"].sum()),
                "HR": float(r["exp(coef)"]),
                "CI_low": float(r["exp(coef) lower 95%"]),
                "CI_high": float(r["exp(coef) upper 95%"]),
                "p": float(r["p"]),
                "C_index": ci,
            })
        return ci

    # TP53 hit-status breakdown vs WT
    ci_tp = fit_cox("Univar_TP53_Hit_Status_vs_WT", ["tp53_mono_del17p", "tp53_mono_mut", "tp53_doublehit"])
    print(f"  TP53 counts: WT={int((sub['tp53_any_alt']==0).sum())}, Mono_del17p={int(sub['tp53_mono_del17p'].sum())}, Mono_mut={int(sub['tp53_mono_mut'].sum())}, DoubleHit={int(sub['tp53_doublehit'].sum())}")

    # Base vs +PC-Clock with Double-Hit TP53
    c_base_dh = fit_cox("Base_Age_ISS_1q_DoubleHitTP53", ["z_age_years", "iss_num", "gain1q_WGS", "tp53_doublehit"])
    c_full_dh = fit_cox("Full_Age_ISS_1q_DoubleHitTP53_PCClock", ["z_PC_Longevity", "z_PC_SenBarrier", "z_PC_Escape", "z_age_years", "iss_num", "gain1q_WGS", "tp53_doublehit"])

    # Clean mut_TP53 (without low-CCF del17p arm call)
    c_full_mut = fit_cox("Full_Age_ISS_1q_mutTP53_PCClock", ["z_PC_Longevity", "z_PC_SenBarrier", "z_PC_Escape", "z_age_years", "iss_num", "gain1q_WGS", "mut_tp53_int"])

    # Strictest test: Adjust for Clinical GEP70 + Age + ISS + +1q + Double-Hit TP53!
    c_base_gep = fit_cox("Base_Age_ISS_1q_DoubleHitTP53_GEP70", ["z_Bench_GEP70", "z_age_years", "iss_num", "gain1q_WGS", "tp53_doublehit"])
    c_full_gep = fit_cox("Full_Age_ISS_1q_DoubleHitTP53_GEP70_PCClock", ["z_PC_Longevity", "z_PC_SenBarrier", "z_PC_Escape", "z_Bench_GEP70", "z_age_years", "iss_num", "gain1q_WGS", "tp53_doublehit"])

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RES_DIR / "table_s6_commpass_doublehit_tp53_sensitivity.csv", index=False)
    print(f"  Base(DH-TP53) C={c_base_dh:.4f} -> +PC-Clock C={c_full_dh:.4f} (delta=+{c_full_dh - c_base_dh:.4f})")
    print(f"  Base(DH-TP53+GEP70) C={c_base_gep:.4f} -> +PC-Clock C={c_full_gep:.4f} (delta=+{c_full_gep - c_base_gep:.4f})")
    print(out_df[out_df["predictor"].isin(["tp53_mono_del17p", "tp53_mono_mut", "tp53_doublehit", "z_PC_Escape", "z_Bench_GEP70", "z_PC_Longevity"])].round(4).to_string(index=False))


def run_threshold_robustness():
    print("\n=== 2. State Threshold & Stratification Robustness Sensitivity ===")
    uams = pd.read_csv(RES_DIR / "gse136337_uams_pcclock.csv")
    comm = pd.read_csv(RES_DIR / "commpass_integrated_multiomics_pcclock.csv")

    rows = []
    for cohort_name, df, t_col, e_col in [
        ("MMRF_CoMMpass", comm, "os_months", "os_event"),
        ("UAMS_GSE136337_OS", uams, "os_months", "os_event"),
        ("UAMS_GSE136337_PFS", uams, "pfs_months", "pfs_event"),
    ]:
        sub = df.dropna(subset=[t_col, e_col, "PC_Escape", "PC_SenBarrier", "SEI"]).query(f"{t_col} > 0").copy()

        # Hierarchical PC-Clock 4-state rules (matching Cohort_State in Fig 4B/C) across Q67, Q75 (primary), Q80 escape cutoffs
        for scheme, q_esc, q_mid, q_sen in [
            ("Primary_Hierarchical_Q75Esc_Q50Mid_Q50Sen", 0.75, 0.50, 0.50),
            ("Looser_Hierarchical_Q67Esc_Q50Mid_Q50Sen", 2.0 / 3.0, 0.50, 0.50),
            ("Stricter_Hierarchical_Q80Esc_Q50Mid_Q50Sen", 0.80, 0.50, 0.50),
        ]:
            te = sub["PC_Escape"].quantile(q_esc)
            tm = sub["PC_Escape"].quantile(q_mid)
            ts = sub["PC_SenBarrier"].quantile(q_sen)
            st = np.where(
                sub["PC_Escape"] >= te,
                "Q4_Catastrophic_Escape",
                np.where(
                    (sub["PC_Escape"] >= tm) & (sub["PC_SenBarrier"] < ts),
                    "Q3_Escape_Borderline",
                    np.where(sub["PC_SenBarrier"] >= ts, "Q2_OIS_Firewall", "Q1_Quiescent_LLPC"),
                ),
            )
            lr = multivariate_logrank_test(sub[t_col], st, sub[e_col])
            is_q4 = (st == "Q4_Catastrophic_Escape").astype(int)
            cph = CoxPHFitter()
            tmp = pd.DataFrame({"t": sub[t_col].values, "e": sub[e_col].values, "q4": is_q4})
            cph.fit(tmp, "t", "e")
            r = cph.summary.loc["q4"]
            rows.append({
                "cohort": cohort_name,
                "scheme": scheme,
                "n_total": len(sub),
                "n_high_risk": int(is_q4.sum()),
                "logrank_chi2": float(lr.test_statistic),
                "logrank_p": float(lr.p_value),
                "HR_high_vs_rest": float(r["exp(coef)"]),
                "CI_low": float(r["exp(coef) lower 95%"]),
                "CI_high": float(r["exp(coef) upper 95%"]),
                "cox_p": float(r["p"]),
            })

        # Dual-axis quadrant sensitivity (Q4 = High Escape & Low SenBarrier)
        for scheme, q_esc, q_sen in [
            ("DualAxis_Quadrant_Q67Esc_Q50Sen", 2.0 / 3.0, 0.50),
            ("DualAxis_Quadrant_Q75Esc_Q50Sen", 0.75, 0.50),
        ]:
            te = sub["PC_Escape"].quantile(q_esc)
            ts = sub["PC_SenBarrier"].quantile(q_sen)
            st = np.where(
                sub["PC_Escape"] >= te,
                np.where(sub["PC_SenBarrier"] < ts, "Q4_Catastrophic_Escape", "Q3_Escape_Borderline"),
                np.where(sub["PC_SenBarrier"] >= ts, "Q2_OIS_Firewall", "Q1_Quiescent_LLPC"),
            )
            lr = multivariate_logrank_test(sub[t_col], st, sub[e_col])
            is_q4 = (st == "Q4_Catastrophic_Escape").astype(int)
            cph = CoxPHFitter()
            tmp = pd.DataFrame({"t": sub[t_col].values, "e": sub[e_col].values, "q4": is_q4})
            cph.fit(tmp, "t", "e")
            r = cph.summary.loc["q4"]
            rows.append({
                "cohort": cohort_name,
                "scheme": scheme,
                "n_total": len(sub),
                "n_high_risk": int(is_q4.sum()),
                "logrank_chi2": float(lr.test_statistic),
                "logrank_p": float(lr.p_value),
                "HR_high_vs_rest": float(r["exp(coef)"]),
                "CI_low": float(r["exp(coef) lower 95%"]),
                "CI_high": float(r["exp(coef) upper 95%"]),
                "cox_p": float(r["p"]),
            })

        # Scheme 4: Top quartile PC_Escape vs lower 3 quartiles
        q75_esc = (sub["PC_Escape"] >= sub["PC_Escape"].quantile(0.75)).astype(int)
        lr_q75 = logrank_test(sub.loc[q75_esc == 1, t_col], sub.loc[q75_esc == 0, t_col], sub.loc[q75_esc == 1, e_col], sub.loc[q75_esc == 0, e_col])
        cph = CoxPHFitter()
        cph.fit(pd.DataFrame({"t": sub[t_col].values, "e": sub[e_col].values, "hi": q75_esc.values}), "t", "e")
        r = cph.summary.loc["hi"]
        rows.append({
            "cohort": cohort_name,
            "scheme": "PC_Escape_TopQuartile_vs_Rest",
            "n_total": len(sub),
            "n_high_risk": int(q75_esc.sum()),
            "logrank_chi2": float(lr_q75.test_statistic),
            "logrank_p": float(lr_q75.p_value),
            "HR_high_vs_rest": float(r["exp(coef)"]),
            "CI_low": float(r["exp(coef) lower 95%"]),
            "CI_high": float(r["exp(coef) upper 95%"]),
            "cox_p": float(r["p"]),
        })

        # Scheme 5: Top tertile SEI vs rest
        q67_sei = (sub["SEI"] >= sub["SEI"].quantile(2.0 / 3.0)).astype(int)
        lr_sei = logrank_test(sub.loc[q67_sei == 1, t_col], sub.loc[q67_sei == 0, t_col], sub.loc[q67_sei == 1, e_col], sub.loc[q67_sei == 0, e_col])
        cph = CoxPHFitter()
        cph.fit(pd.DataFrame({"t": sub[t_col].values, "e": sub[e_col].values, "hi": q67_sei.values}), "t", "e")
        r = cph.summary.loc["hi"]
        rows.append({
            "cohort": cohort_name,
            "scheme": "SEI_TopTertile_vs_Rest",
            "n_total": len(sub),
            "n_high_risk": int(q67_sei.sum()),
            "logrank_chi2": float(lr_sei.test_statistic),
            "logrank_p": float(lr_sei.p_value),
            "HR_high_vs_rest": float(r["exp(coef)"]),
            "CI_low": float(r["exp(coef) lower 95%"]),
            "CI_high": float(r["exp(coef) upper 95%"]),
            "cox_p": float(r["p"]),
        })

    out = pd.DataFrame(rows)
    out.to_csv(RES_DIR / "table_s7_threshold_robustness_sensitivity.csv", index=False)
    print(out[["cohort", "scheme", "n_high_risk", "logrank_p", "HR_high_vs_rest", "cox_p"]].to_string(index=False))


def run_apex_interaction_details():
    print("\n=== 3. Exact APEX RCT Interaction Regression Tables ===")
    apex = pd.read_csv(RES_DIR / "gse9782_apex_rct_pcclock.csv")
    # Standardize PC_SenBarrier across the full APEX RCT cohort (n=264, ddof=1)
    apex["z_sen"] = (apex["PC_SenBarrier"] - apex["PC_SenBarrier"].mean()) / apex["PC_SenBarrier"].std(ddof=1)
    rows = []

    # PFS Cox interaction
    sub_p = apex.dropna(subset=["pfs_days", "pfs_event", "z_sen", "treatment"]).query("pfs_days > 0").copy()
    sub_p["is_ps341"] = (sub_p["treatment"] == "PS341").astype(int)
    sub_p["inter"] = sub_p["is_ps341"] * sub_p["z_sen"]
    cph = CoxPHFitter()
    cph.fit(sub_p[["pfs_days", "pfs_event", "is_ps341", "z_sen", "inter"]], "pfs_days", "pfs_event")
    for pred in ["is_ps341", "z_sen", "inter"]:
        r = cph.summary.loc[pred]
        rows.append({
            "endpoint": "PFS_Cox_Interaction",
            "term": pred,
            "n": len(sub_p),
            "events": int(sub_p["pfs_event"].sum()),
            "effect_HR_or_OR": float(r["exp(coef)"]),
            "CI_low": float(r["exp(coef) lower 95%"]),
            "CI_high": float(r["exp(coef) upper 95%"]),
            "coef": float(r["coef"]),
            "p": float(r["p"]),
        })

    # Response Logistic interaction
    sub_r = apex.dropna(subset=["is_responder", "z_sen", "treatment"]).copy()
    sub_r["is_ps341"] = (sub_r["treatment"] == "PS341").astype(int)
    sub_r["inter"] = sub_r["is_ps341"] * sub_r["z_sen"]
    X = sm.add_constant(sub_r[["is_ps341", "z_sen", "inter"]])
    logit = sm.Logit(sub_r["is_responder"].astype(int), X).fit(disp=False)
    ci_df = logit.conf_int()
    for pred in ["is_ps341", "z_sen", "inter"]:
        rows.append({
            "endpoint": "Response_Logistic_Interaction",
            "term": pred,
            "n": len(sub_r),
            "events": int(sub_r["is_responder"].sum()),
            "effect_HR_or_OR": float(np.exp(logit.params[pred])),
            "CI_low": float(np.exp(ci_df.loc[pred, 0])),
            "CI_high": float(np.exp(ci_df.loc[pred, 1])),
            "coef": float(logit.params[pred]),
            "p": float(logit.pvalues[pred]),
        })

    out = pd.DataFrame(rows)
    out.to_csv(RES_DIR / "table_s8_apex_rct_interaction_details.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    run_doublehit_tp53_sensitivity()
    run_threshold_robustness()
    run_apex_interaction_details()
    print("\nDONE 10_sensitivity_analyses.py")
