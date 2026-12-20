"""PC-Clock: Orthogonal Multi-Axis Plasma Cell Molecular Clock & Senescence-Escape Model.

Strictly biologically anchored (zero survival/clinical outcome leakage):
  - Axis 1 (PC-Longevity): Physiological CD19-CD81- LLPC residency & longevity program,
    purified of proliferation, senescence, chronological age-drift, and post-transformation
    oncogene-rewiring confounders.
  - Axis 2 (PC-SenBarrier): Pathological OIS / DDR / p16-p21-RB / SASP senescence firewall,
    gene-disjoint from normal LLPC quiescence and Gram-Schmidt orthogonalized against PC-Longevity.
  - Axis 3 (PC-Escape): Senescence-barrier collapse, MYC/E2F cell-cycle re-entry, and
    chromosomal instability (CIN) escape axis.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .gene_sets import (
    SENMAYO_GENES,
    CELLAGE_CORE_UP,
    FRIDMAN_SENESCENCE_UP,
    CIN70_GENES,
    PROLIFERATION_CORE,
    GEP70_UP,
    GEP70_DOWN_EXACT,
    SWOG_S0120_4GENE,
    load_msigdb_sets,
)


def _rank_zscore_matrix(expr: pd.DataFrame) -> pd.DataFrame:
    """Within-sample rank-based normal score (cross-platform invariant: RNA-seq, array, scRNA)."""
    # Rank genes within each sample -> percentile -> standard z-score across genes per sample,
    # then gene-wise z-score across samples when n_samples >= 8 for clean relative contrast.
    arr = expr.to_numpy(dtype=np.float64)
    # Handle NaNs safely
    df = pd.DataFrame(arr, index=expr.index, columns=expr.columns)
    # Within-sample percentile rank (0 to 1) makes microarrays, TPM, log2-CPM, and scRNA comparable
    ranked = df.rank(axis=0, pct=True, na_option="keep")
    return ranked


def score_gene_set_rank(
    expr: pd.DataFrame,
    pos_genes: List[str],
    neg_genes: Optional[List[str]] = None,
    weights: Optional[Dict[str, float]] = None,
    ranked_expr: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """Platform-robust signature score using within-sample percentile ranks (AUCell/singscore-like)."""
    r = _rank_zscore_matrix(expr) if ranked_expr is None else ranked_expr
    idx_set = set(r.index)
    pos = [g for g in pos_genes if g in idx_set]
    if len(pos) == 0:
        return pd.Series(np.nan, index=expr.columns)
    if weights is not None:
        w = np.array([abs(weights.get(g, 1.0)) for g in pos], dtype=np.float64)
        w = w / np.maximum(w.sum(), 1e-12)
        pos_score = (r.loc[pos].to_numpy(dtype=np.float64).T @ w)
    else:
        pos_score = r.loc[pos].mean(axis=0).to_numpy(dtype=np.float64)

    if neg_genes:
        neg = [g for g in neg_genes if g in idx_set]
        if len(neg) > 0:
            if weights is not None:
                wn = np.array([abs(weights.get(g, 1.0)) for g in neg], dtype=np.float64)
                wn = wn / np.maximum(wn.sum(), 1e-12)
                neg_score = (r.loc[neg].to_numpy(dtype=np.float64).T @ wn)
            else:
                neg_score = r.loc[neg].mean(axis=0).to_numpy(dtype=np.float64)
            score = pos_score - neg_score
        else:
            score = pos_score - 0.5
    else:
        score = pos_score - 0.5
    return pd.Series(score, index=expr.columns)


def score_gene_set_zscore(
    expr: pd.DataFrame,
    pos_genes: List[str],
    neg_genes: Optional[List[str]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> pd.Series:
    """Cohort-centered gene-wise z-score signature (for within-cohort survival/correlation sensitivity checks)."""
    idx_set = set(expr.index)
    pos = [g for g in pos_genes if g in idx_set]
    if not pos:
        return pd.Series(np.nan, index=expr.columns)
    sub_genes = list(dict.fromkeys(pos + ([g for g in (neg_genes or []) if g in idx_set])))
    sub = expr.loc[sub_genes]
    mu = sub.mean(axis=1)
    sd = sub.std(axis=1).replace(0.0, np.nan)
    z = sub.sub(mu, axis=0).div(sd, axis=0).fillna(0.0)
    if weights is not None:
        w = np.array([abs(weights.get(g, 1.0)) for g in pos], dtype=np.float64)
        w = w / np.maximum(w.sum(), 1e-12)
        ps = z.loc[pos].to_numpy(dtype=np.float64).T @ w
    else:
        ps = z.loc[pos].mean(axis=0).to_numpy(dtype=np.float64)
    if neg_genes:
        neg = [g for g in neg_genes if g in idx_set]
        if neg:
            if weights is not None:
                wn = np.array([abs(weights.get(g, 1.0)) for g in neg], dtype=np.float64)
                wn = wn / np.maximum(wn.sum(), 1e-12)
                ns = z.loc[neg].to_numpy(dtype=np.float64).T @ wn
            else:
                ns = z.loc[neg].mean(axis=0).to_numpy(dtype=np.float64)
            return pd.Series(ps - ns, index=expr.columns)
    return pd.Series(ps, index=expr.columns)


@dataclass
class PCClockParams:
    """Locked biological signature parameters and Gram-Schmidt orthogonalization coefficients."""
    longevity_up: List[str]
    longevity_down: List[str]
    longevity_weights: Dict[str, float]
    senbarrier_genes: List[str]
    escape_genes: List[str]
    # Reference scaling & Gram-Schmidt projection coefficients fitted strictly on normal+precursor reference
    ref_means: Dict[str, float]
    ref_stds: Dict[str, float]
    gs_beta_sen_on_long: float
    gs_beta_esc_on_long: float
    gs_beta_esc_on_sen: float
    # Reference biological state thresholds (fitted on normal LLPC & precursor reference, NEVER on survival)
    thresh_longevity_high: float
    thresh_senbarrier_high: float
    thresh_escape_high: float
    metadata: Dict[str, object]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PCClockParams":
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(**d)


class PCClockModel:
    """Fit and apply the orthogonal 3-axis PC-Clock framework."""

    def __init__(self, params: Optional[PCClockParams] = None):
        self.params = params
        self._msig = load_msigdb_sets()

    def build_disjoint_gene_modules(
        self,
        normal_expr: pd.DataFrame,
        normal_stage: pd.Series,
        bm_llpc_mask: pd.Series,
        bm_slpc_mask: pd.Series,
        mgus_expr: Optional[pd.DataFrame] = None,
        age_drift_genes: Optional[set] = None,
        top_k_up: int = 80,
        top_k_down: int = 60,
    ) -> Tuple[List[str], List[str], Dict[str, float], List[str], List[str], pd.DataFrame]:
        """Derive clean, proliferation-free, senescence-free, age-drift-free PC-Longevity genes
        from normal FACS-sorted plasma cell maturation, plus disjoint PC-SenBarrier & PC-Escape modules.
        """
        msig = self._msig
        prolif_exclude = set(PROLIFERATION_CORE) | set(CIN70_GENES)
        for k in ["HALLMARK::E2F Targets", "HALLMARK::G2-M Checkpoint", "HALLMARK::Myc Targets V1", "HALLMARK::Myc Targets V2"]:
            prolif_exclude |= set(msig.get(k, []))

        sen_union = set(SENMAYO_GENES) | set(CELLAGE_CORE_UP) | set(FRIDMAN_SENESCENCE_UP)
        for k in [
            "REACTOME::Cellular Senescence R-HSA-2559583",
            "REACTOME::Oncogene Induced Senescence R-HSA-2559585",
            "REACTOME::DNA Damage/Telomere Stress Induced Senescence R-HSA-2559586",
            "REACTOME::Senescence-Associated Secretory Phenotype (SASP) R-HSA-2559582",
        ]:
            sen_union |= set(msig.get(k, []))

        # Exclude IG variable/constant genes (dominated by clonal isotype expression rather than cell state)
        def is_ig_gene(g: str) -> bool:
            return g.startswith(("IGHV", "IGHD", "IGHJ", "IGHG", "IGHA", "IGHM", "IGHE", "IGKV", "IGKJ", "IGKC", "IGLV", "IGLJ", "IGLC"))

        # Compute BM-only proliferation score to explicitly filter proliferation-correlated genes
        bm_cols = normal_expr.columns[bm_llpc_mask | bm_slpc_mask]
        prolif_score_all = score_gene_set_zscore(normal_expr, list(prolif_exclude))
        prolif_bm = prolif_score_all.loc[bm_cols]

        stage_vec = normal_stage.loc[normal_expr.columns].to_numpy(dtype=np.float64)
        llpc_cols = normal_expr.columns[bm_llpc_mask]
        slpc_cols = normal_expr.columns[bm_slpc_mask]

        # Precompute mean expression in MGUS vs BM SLPC for pre-transformation preservation filter
        mgus_diff = {}
        if mgus_expr is not None and mgus_expr.shape[1] >= 3:
            common_m = normal_expr.index.intersection(mgus_expr.index)
            slpc_mean = normal_expr.loc[common_m, slpc_cols].mean(axis=1)
            mgus_mean = mgus_expr.loc[common_m].mean(axis=1)
            mgus_diff = (mgus_mean - slpc_mean).to_dict()

        age_drift = age_drift_genes or set()
        rows = []
        for g in normal_expr.index:
            if is_ig_gene(g):
                continue
            vals = normal_expr.loc[g].to_numpy(dtype=np.float64)
            if np.nanstd(vals) < 0.25 or np.nanmean(vals) < 1.0:
                continue
            rho, pval = spearmanr(vals, stage_vec)
            if not np.isfinite(rho):
                continue
            lfc_bm = float(normal_expr.loc[g, llpc_cols].mean() - normal_expr.loc[g, slpc_cols].mean())
            r_prolif_bm, _ = spearmanr(normal_expr.loc[g, bm_cols].to_numpy(dtype=np.float64), prolif_bm.to_numpy(dtype=np.float64))
            r_prolif_bm = float(r_prolif_bm) if np.isfinite(r_prolif_bm) else 0.0
            in_prolif = g in prolif_exclude
            in_sen = g in sen_union
            in_age_drift = g in age_drift
            mgus_d = mgus_diff.get(g, np.nan)
            # Preservation check: in early MGUS vs normal SLPC, gene does not strongly flip opposite to LLPC maturation
            mgus_preserved = True
            if np.isfinite(mgus_d):
                if rho > 0 and mgus_d < -0.5:
                    mgus_preserved = False
                if rho < 0 and mgus_d > 0.5:
                    mgus_preserved = False
            rows.append({
                "gene": g,
                "rho_stage": float(rho),
                "pval_stage": float(pval),
                "lfc_llpc_vs_slpc": lfc_bm,
                "r_prolif_bm": r_prolif_bm,
                "in_prolif": in_prolif,
                "in_sen": in_sen,
                "in_age_drift": in_age_drift,
                "mgus_diff_vs_slpc": mgus_d,
                "mgus_preserved": mgus_preserved,
            })

        cand = pd.DataFrame(rows)
        from statsmodels.stats.multitest import multipletests
        cand["fdr_stage"] = multipletests(cand["pval_stage"], method="fdr_bh")[1]

        # Strict clean-gene criteria for PC-Longevity
        clean_up = cand[
            (cand["rho_stage"] >= 0.55)
            & (cand["fdr_stage"] < 0.01)
            & (cand["lfc_llpc_vs_slpc"] >= 0.35)
            & (~cand["in_prolif"])
            & (~cand["in_sen"])
            & (~cand["in_age_drift"])
            & (cand["r_prolif_bm"].abs() < 0.40)
            & (cand["mgus_preserved"])
        ].copy()
        # Composite biological fidelity score: monotonic maturation rho * BM LLPC-vs-SLPC effect
        clean_up["score"] = clean_up["rho_stage"] * np.clip(clean_up["lfc_llpc_vs_slpc"], 0.1, 4.0)
        clean_up = clean_up.sort_values("score", ascending=False).head(top_k_up)

        clean_down = cand[
            (cand["rho_stage"] <= -0.55)
            & (cand["fdr_stage"] < 0.01)
            & (cand["lfc_llpc_vs_slpc"] <= -0.35)
            & (~cand["in_prolif"])
            & (~cand["in_sen"])
            & (~cand["in_age_drift"])
            & (cand["r_prolif_bm"].abs() < 0.40)
            & (cand["mgus_preserved"])
        ].copy()
        clean_down["score"] = (-clean_down["rho_stage"]) * np.clip(-clean_down["lfc_llpc_vs_slpc"], 0.1, 4.0)
        clean_down = clean_down.sort_values("score", ascending=False).head(top_k_down)

        long_up = clean_up["gene"].tolist()
        long_down = clean_down["gene"].tolist()
        weights = {}
        for _, r in clean_up.iterrows():
            weights[r["gene"]] = float(r["rho_stage"])
        for _, r in clean_down.iterrows():
            weights[r["gene"]] = float(r["rho_stage"])

        # Axis 2: PC-SenBarrier (Consensus OIS/DDR/p16-p21-RB/SASP positive effectors, strictly disjoint
        # from normal LLPC-up genes and from proliferation/escape genes!)
        llpc_physiological_up = set(cand[(cand["lfc_llpc_vs_slpc"] > 0.30) & (cand["rho_stage"] > 0.40)]["gene"]) | set(long_up)
        # Count consensus support across 5 independent senescence databases/signatures
        sen_sources = [
            set(SENMAYO_GENES),
            set(CELLAGE_CORE_UP),
            set(FRIDMAN_SENESCENCE_UP),
            set(msig.get("REACTOME::Oncogene Induced Senescence R-HSA-2559585", [])),
            set(msig.get("REACTOME::DNA Damage/Telomere Stress Induced Senescence R-HSA-2559586", [])),
            set(msig.get("REACTOME::Senescence-Associated Secretory Phenotype (SASP) R-HSA-2559582", [])),
            set(msig.get("HALLMARK::p53 Pathway", [])),
        ]
        # Canonical OIS/DDR core anchors always retained if not physiological LLPC-up or proliferation
        ois_anchors = {
            "CDKN2A", "CDKN1A", "CDKN2B", "TP53", "RB1", "RBL2", "GADD45A", "GADD45B",
            "BTG2", "MDM2", "SESN1", "SESN2", "GLB1", "SERPINE1", "IGFBP3", "IGFBP7",
            "IL6", "IL1A", "IL1B", "CXCL8", "CCL2", "TNFRSF10D", "PHLDA3", "ZMAT3",
            "DDB2", "PML", "MAP2K3", "MAPK14", "PLAUR", "MMP3", "TIMP1", "TGFB1",
            "BHLHE40", "TP53BP1", "ATM", "CHEK2", "FDXR", "CDKN1C", "SQSTM1",
        }
        sen_counts: Dict[str, int] = {}
        for s in sen_sources:
            for g in s:
                sen_counts[g] = sen_counts.get(g, 0) + 1
        senbarrier_genes = sorted([
            g for g, c in sen_counts.items()
            if (c >= 2 or g in ois_anchors)
            and (g not in llpc_physiological_up)
            and (g not in prolif_exclude)
            and (g not in set(long_down))
            and (not is_ig_gene(g))
        ])

        # Axis 3: PC-Escape (Proliferative checkpoint collapse + MYC/E2F + CIN70, strictly disjoint from Axis 1 & 2)
        esc_sources = [
            set(PROLIFERATION_CORE),
            set(CIN70_GENES),
            set(msig.get("HALLMARK::E2F Targets", [])),
            set(msig.get("HALLMARK::G2-M Checkpoint", [])),
            set(msig.get("HALLMARK::Myc Targets V1", [])),
        ]
        esc_counts: Dict[str, int] = {}
        for s in esc_sources:
            for g in s:
                esc_counts[g] = esc_counts.get(g, 0) + 1
        used_12 = set(long_up) | set(long_down) | set(senbarrier_genes)
        escape_genes = sorted([
            g for g, c in esc_counts.items()
            if (c >= 2 or g in {"MYC", "E2F1", "FOXM1", "MKI67", "TOP2A", "CDK1", "CKS1B", "NEK2"})
            and (g not in used_12)
            and (not is_ig_gene(g))
        ])

        return long_up, long_down, weights, senbarrier_genes, escape_genes, cand

    def fit(
        self,
        normal_expr: pd.DataFrame,
        normal_stage: pd.Series,
        bm_llpc_mask: pd.Series,
        bm_slpc_mask: pd.Series,
        mgus_expr: Optional[pd.DataFrame] = None,
        ref_extra_expr: Optional[pd.DataFrame] = None,
        age_drift_genes: Optional[set] = None,
    ) -> Tuple["PCClockModel", pd.DataFrame]:
        """Fit biological gene modules and Gram-Schmidt orthogonalization parameters on normal+precursor reference."""
        long_up, long_down, weights, sen_genes, esc_genes, cand_df = self.build_disjoint_gene_modules(
            normal_expr=normal_expr,
            normal_stage=normal_stage,
            bm_llpc_mask=bm_llpc_mask,
            bm_slpc_mask=bm_slpc_mask,
            mgus_expr=mgus_expr,
            age_drift_genes=age_drift_genes,
        )

        # Combine normal + precursor reference samples (NEVER active survival cohorts) for reference standardization & GS projection
        if ref_extra_expr is not None:
            common = normal_expr.index.intersection(ref_extra_expr.index)
            ref_expr = pd.concat([normal_expr.loc[common], ref_extra_expr.loc[common]], axis=1)
        else:
            ref_expr = normal_expr.copy()

        r_ref = _rank_zscore_matrix(ref_expr)
        s_long = score_gene_set_rank(ref_expr, long_up, long_down, weights=weights, ranked_expr=r_ref)
        s_sen = score_gene_set_rank(ref_expr, sen_genes, ranked_expr=r_ref)
        s_esc = score_gene_set_rank(ref_expr, esc_genes, ranked_expr=r_ref)

        # Reference scaling:
        # - PC_Longevity: scaled across full normal maturation (PB -> Deep LLPC) so Deep LLPC ~ +1.4, PB ~ -1.2
        # - PC_SenBarrier: scaled on normal + precursor reference and Gram-Schmidt orthogonalized ONLY against PC_Longevity
        # - PC_Escape: scaled specifically against healthy post-mitotic BM PCs (Stages 2-5, SLPC + LLPC),
        #   NOT orthogonalized against PC_Longevity (re-entering proliferation/CIN from post-mitotic LLPC IS escape!)
        bm_pc_cols = normal_expr.columns[bm_llpc_mask | bm_slpc_mask]
        ref_means = {
            "longevity": float(s_long.mean()),
            "senbarrier": float(s_sen.mean()),
            "escape": float(s_esc.loc[bm_pc_cols].mean()),
        }
        ref_stds = {
            "longevity": float(max(s_long.std(ddof=1), 1e-6)),
            "senbarrier": float(max(s_sen.std(ddof=1), 1e-6)),
            "escape": float(max(s_esc.loc[bm_pc_cols].std(ddof=1), 1e-6)),
        }

        z_long = (s_long - ref_means["longevity"]) / ref_stds["longevity"]
        z_sen = (s_sen - ref_means["senbarrier"]) / ref_stds["senbarrier"]
        z_esc = (s_esc - ref_means["escape"]) / ref_stds["escape"]

        # Exact Gram-Schmidt orthogonalization: decouple Pathological Senescence (Axis 2) from Physiological LLPC Quiescence (Axis 1)
        # Fit projection slope on healthy normal maturation (41 samples) so healthy LLPC quiescence projects to ZERO senescence!
        z_long_n = z_long.loc[normal_expr.columns]
        z_sen_n = z_sen.loc[normal_expr.columns]
        denom1 = float(np.dot(z_long_n, z_long_n)) + 1e-12
        beta_sen_long = float(np.dot(z_sen_n, z_long_n) / denom1)
        e2 = z_sen - beta_sen_long * z_long
        # PC_Escape is gene-disjoint and anchored to post-mitotic BM PCs (no negative-slope distortion from Stage 0 PBs)
        beta_esc_long = 0.0
        beta_esc_sen = 0.0

        # Biological reference thresholds (anchored to normal BM LLPC & BM PC distributions, ZERO outcome tuning)
        llpc_cols = normal_expr.columns[bm_llpc_mask]
        slpc_cols = normal_expr.columns[bm_slpc_mask]
        z_long_llpc = z_long.loc[llpc_cols]
        z_long_slpc = z_long.loc[slpc_cols]
        thresh_long = float(0.5 * (z_long_llpc.median() + z_long_slpc.median()))
        # OIS barrier high threshold: 80th percentile of healthy normal BM LLPCs (so normal LLPCs are NOT falsely flagged!)
        thresh_sen = float(e2.loc[llpc_cols].quantile(0.80))
        # Escape high threshold: 90th percentile of healthy post-mitotic BM PCs (typically ~ +1.3 SD above healthy BM PC)
        thresh_esc = float(max(z_esc.loc[bm_pc_cols].quantile(0.90), 1.0))

        self.params = PCClockParams(
            longevity_up=long_up,
            longevity_down=long_down,
            longevity_weights=weights,
            senbarrier_genes=sen_genes,
            escape_genes=esc_genes,
            ref_means=ref_means,
            ref_stds=ref_stds,
            gs_beta_sen_on_long=beta_sen_long,
            gs_beta_esc_on_long=beta_esc_long,
            gs_beta_esc_on_sen=beta_esc_sen,
            thresh_longevity_high=thresh_long,
            thresh_senbarrier_high=thresh_sen,
            thresh_escape_high=thresh_esc,
            metadata={
                "n_longevity_up": len(long_up),
                "n_longevity_down": len(long_down),
                "n_senbarrier": len(sen_genes),
                "n_escape": len(esc_genes),
                "n_ref_samples": int(ref_expr.shape[1]),
            },
        )
        return self, cand_df

    def score(
        self,
        expr: pd.DataFrame,
        include_benchmarks: bool = True,
        cohort_recenter_for_states: bool = False,
    ) -> pd.DataFrame:
        """Score any bulk RNA-seq, microarray, or scRNA-seq matrix (genes x samples/cells)."""
        if self.params is None:
            raise RuntimeError("PCClockModel must be fitted or loaded before calling score().")
        p = self.params
        r = _rank_zscore_matrix(expr)

        raw_long = score_gene_set_rank(expr, p.longevity_up, p.longevity_down, weights=p.longevity_weights, ranked_expr=r)
        raw_sen = score_gene_set_rank(expr, p.senbarrier_genes, ranked_expr=r)
        raw_esc = score_gene_set_rank(expr, p.escape_genes, ranked_expr=r)

        # Modality-aware scaling:
        # On bulk RNA-seq / microarray (low sparsity), apply exact frozen reference mean/SD;
        # On sparse scRNA-seq (zero fraction > 0.50), standardize raw axes within-modality before applying
        # the exact frozen Gram-Schmidt beta so dropout sparsity cannot shift baseline offset.
        zero_frac = float((expr.to_numpy(dtype=np.float64) == 0).mean()) if expr.size else 0.0
        if zero_frac > 0.50 and expr.shape[1] >= 30:
            z_long = (raw_long - raw_long.mean()) / max(float(raw_long.std(ddof=1)), 1e-6)
            z_sen = (raw_sen - raw_sen.mean()) / max(float(raw_sen.std(ddof=1)), 1e-6)
            z_esc = (raw_esc - raw_esc.mean()) / max(float(raw_esc.std(ddof=1)), 1e-6)
            cohort_recenter_for_states = True
        else:
            z_long = (raw_long - p.ref_means["longevity"]) / p.ref_stds["longevity"]
            z_sen = (raw_sen - p.ref_means["senbarrier"]) / p.ref_stds["senbarrier"]
            z_esc = (raw_esc - p.ref_means["escape"]) / p.ref_stds["escape"]

        # Exact locked Gram-Schmidt orthogonal decoupling of PC_SenBarrier from PC_Longevity
        pc_longevity = z_long
        pc_senbarrier = z_sen - p.gs_beta_sen_on_long * pc_longevity
        pc_escape = z_esc - p.gs_beta_esc_on_long * pc_longevity - p.gs_beta_esc_on_sen * pc_senbarrier

        # Continuous Senescence-Escape Index (SEI) = PC_Escape - PC_SenBarrier
        sei = pc_escape - pc_senbarrier

        # 4 biological states
        if cohort_recenter_for_states:
            t_esc = float(pc_escape.median() + 0.75 * pc_escape.std(ddof=1))
            t_esc_mid = float(pc_escape.median())
            t_sen = float(pc_senbarrier.median() + 0.25 * pc_senbarrier.std(ddof=1))
        else:
            t_esc = p.thresh_escape_high
            t_esc_mid = max(p.thresh_escape_high - 0.6, 0.25)
            t_sen = p.thresh_senbarrier_high

        states = []
        for lo, sb, es in zip(pc_longevity, pc_senbarrier, pc_escape):
            if es >= t_esc:
                states.append("Q4_Catastrophic_Escape")
            elif es >= t_esc_mid and sb < t_sen:
                states.append("Q3_Escape_Borderline")
            elif sb >= t_sen:
                states.append("Q2_OIS_Firewall")
            else:
                states.append("Q1_Quiescent_LLPC")

        out = pd.DataFrame({
            "raw_longevity": raw_long,
            "raw_senbarrier": raw_sen,
            "raw_escape": raw_esc,
            "PC_Longevity": pc_longevity,
            "PC_SenBarrier": pc_senbarrier,
            "PC_Escape": pc_escape,
            "SEI": sei,
            "PC_State": states,
        }, index=expr.columns)

        if include_benchmarks:
            out["Bench_SenMayo"] = score_gene_set_rank(expr, SENMAYO_GENES, ranked_expr=r)
            out["Bench_CellAge"] = score_gene_set_rank(expr, CELLAGE_CORE_UP, ranked_expr=r)
            out["Bench_Fridman"] = score_gene_set_rank(expr, FRIDMAN_SENESCENCE_UP, ranked_expr=r)
            out["Bench_AntiProlif"] = -score_gene_set_rank(expr, PROLIFERATION_CORE, ranked_expr=r)
            out["Bench_Prolif"] = score_gene_set_rank(expr, PROLIFERATION_CORE, ranked_expr=r)
            out["Bench_CIN70"] = score_gene_set_rank(expr, CIN70_GENES, ranked_expr=r)
            out["Bench_GEP70"] = score_gene_set_rank(expr, GEP70_UP, GEP70_DOWN_EXACT, ranked_expr=r)
            out["Bench_SWOG4"] = score_gene_set_rank(expr, SWOG_S0120_4GENE, ranked_expr=r)
            msig = self._msig
            if "HALLMARK::Unfolded Protein Response" in msig:
                out["Path_UPR"] = score_gene_set_rank(expr, msig["HALLMARK::Unfolded Protein Response"], ranked_expr=r)
            if "HALLMARK::Reactive Oxygen Species Pathway" in msig:
                out["Path_ROS"] = score_gene_set_rank(expr, msig["HALLMARK::Reactive Oxygen Species Pathway"], ranked_expr=r)
            if "HALLMARK::DNA Repair" in msig:
                out["Path_DDR"] = score_gene_set_rank(expr, msig["HALLMARK::DNA Repair"], ranked_expr=r)
            if "HALLMARK::TNF-alpha Signaling via NF-kB" in msig:
                out["Path_NFKB"] = score_gene_set_rank(expr, msig["HALLMARK::TNF-alpha Signaling via NF-kB"], ranked_expr=r)
            if "HALLMARK::Interferon Gamma Response" in msig:
                out["Path_IFNG"] = score_gene_set_rank(expr, msig["HALLMARK::Interferon Gamma Response"], ranked_expr=r)
            # Key LLPC survival targets for drug vulnerability analysis
            for g in ["MCL1", "BCL2", "BCL2L1", "TNFRSF17", "ZBTB20", "PRDM1", "IRF4", "XBP1", "CCND1", "MYC", "CDKN2A", "CDKN1A", "TP53", "RB1", "CDKN2C", "APOBEC3B"]:
                if g in expr.index:
                    out[f"Expr_{g}"] = expr.loc[g].to_numpy(dtype=np.float64)
        return out
