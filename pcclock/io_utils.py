"""I/O utilities for loading GEO matrices, GPL annotations, RNA-seq counts, and gene-length proxies."""
from __future__ import annotations
import gzip
import os
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

from .paths import get_omics_root, get_pool_root

OMICS_ROOT = get_omics_root()
POOL_ROOT = get_pool_root()


def load_grch38_gene_annotations() -> pd.DataFrame:
    p = POOL_ROOT / "gene_annotations_grch38.tsv.gz"
    if not p.exists():
        raise FileNotFoundError(f"Run scripts/01c_build_gene_annotations.py first: {p}")
    return pd.read_csv(p, sep="\t")


def log2_cpm(counts_df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw integer/float count matrix (genes x samples) to log2(CPM + 1)."""
    arr = counts_df.to_numpy(dtype=np.float64)
    lib = np.maximum(arr.sum(axis=0, keepdims=True), 1.0)
    cpm = arr / lib * 1e6
    return pd.DataFrame(np.log2(cpm + 1.0), index=counts_df.index, columns=counts_df.columns)


def load_gpl_mapping(gpl_id: str) -> Dict[str, str]:
    """Load probe -> HGNC gene symbol dictionary from local OMICS_ROOT GPL tables (recursive lookup)."""
    gpl_id = gpl_id.strip().upper()
    candidates = [
        OMICS_ROOT / gpl_id / f"{gpl_id}_probe_symbols.tsv",
        OMICS_ROOT / gpl_id / f"{gpl_id}.annot.gz",
        OMICS_ROOT / "GEO_GPL_Annotations" / f"{gpl_id}.annot.gz",
    ]
    # Also search subdirectories under OMICS_ROOT/<GPL> and GEO_GPL_Annotations
    for base in (OMICS_ROOT / gpl_id, OMICS_ROOT / "GEO_GPL_Annotations", OMICS_ROOT / "GEO公共平台注释"):
        if base.exists():
            for pat in (f"{gpl_id}_probe_symbols.tsv", f"{gpl_id}.annot.gz", f"{gpl_id}_annotation.tsv.gz"):
                candidates.extend(sorted(base.rglob(pat)))
    seen = set()
    uniq_cands = []
    for c in candidates:
        if c not in seen and c.exists():
            seen.add(c)
            uniq_cands.append(c)
    for p in uniq_cands:
        if p.name.endswith("_probe_symbols.tsv"):
            df = pd.read_csv(p, sep="\t")
            c0, c1 = df.columns[0], df.columns[1]
            df = df.dropna(subset=[c0, c1])
            return {
                str(k): str(v).split("///")[0].strip()
                for k, v in zip(df[c0], df[c1])
                if str(v).strip() not in ("", "---", "NA", "nan")
            }
        if p.name.endswith(".annot.gz"):
            mapping: Dict[str, str] = {}
            in_tbl = False
            sym_idx = None
            with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("!platform_table_begin"):
                        in_tbl = True
                        hdr = fh.readline().rstrip("\n").split("\t")
                        for idx, col in enumerate(hdr):
                            if col.lower() in ("gene symbol", "gene_symbol", "symbol"):
                                sym_idx = idx
                                break
                        continue
                    if line.startswith("!platform_table_end"):
                        break
                    if in_tbl and sym_idx is not None:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) > sym_idx:
                            sym = parts[sym_idx].split("///")[0].strip()
                            if sym and sym not in ("---", "NA", "nan"):
                                mapping[parts[0].strip()] = sym
            if mapping:
                return mapping
    return {}


def parse_geo_series_matrix(gz_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Parse a GEO *_series_matrix.txt.gz into (expr_probes_x_samples, sample_meta_df, gpl_id)."""
    meta_rows: Dict[str, list] = {}
    char_lists: list = []
    gpl_id = ""
    table_lines = []
    in_table = False

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!Series_platform_id"):
                parts = line.rstrip("\n").split("\t")
                if len(parts) > 1:
                    gpl_id = parts[1].strip('"')
            elif line.startswith("!Sample_geo_accession"):
                meta_rows["gsm"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                meta_rows["title"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_source_name_ch1"):
                meta_rows["source_name"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                char_lists.append([x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_table:
                table_lines.append(line)

    n = len(meta_rows.get("gsm", []))
    meta = pd.DataFrame({k: v[:n] for k, v in meta_rows.items()})
    for idx, cl in enumerate(char_lists):
        cl = cl[:n]
        # Infer characteristic column key
        keys = [c.split(":", 1)[0].strip().lower().replace(" ", "_") for c in cl if ":" in c]
        col_name = pd.Series(keys).mode().iloc[0] if keys else f"char_{idx}"
        if col_name in meta.columns:
            col_name = f"{col_name}_{idx}"
        vals = [c.split(":", 1)[1].strip() if ":" in c else c for c in cl]
        meta[col_name] = vals

    if not table_lines:
        return pd.DataFrame(), meta, gpl_id

    from io import StringIO
    expr = pd.read_csv(StringIO("".join(table_lines)), sep="\t", index_col=0)
    expr.index = expr.index.astype(str).str.strip('"')
    expr.columns = [str(c).strip('"') for c in expr.columns]
    # Auto-log2 if linear scale (e.g., MAS5 linear intensities > 100)
    vals = expr.to_numpy(dtype=np.float64)
    q99 = np.nanpercentile(vals, 99) if vals.size else 0.0
    if q99 > 50.0:
        expr = pd.DataFrame(np.log2(np.clip(vals, 0.0, None) + 1.0), index=expr.index, columns=expr.columns)
    return expr, meta, gpl_id


def collapse_probes_to_genes(expr: pd.DataFrame, probe2sym: Dict[str, str]) -> pd.DataFrame:
    """Collapse probe-level expression (probes x samples) to HGNC gene symbols by max mean expression."""
    if not probe2sym:
        # Check if Ensembl-based probe IDs (e.g., ENSG00000000003.14_at)
        sample_idx = str(expr.index[0]) if len(expr.index) else ""
        if sample_idx.startswith("ENSG"):
            ann = load_grch38_gene_annotations().drop_duplicates("ensembl_id")
            ens2sym = dict(zip(ann["ensembl_id"], ann["hgnc_symbol"]))
            mapped = [ens2sym.get(str(p).split(".")[0].split("_")[0], "") for p in expr.index]
        else:
            return expr
    else:
        mapped = [probe2sym.get(str(p), "") for p in expr.index]

    df = expr.copy()
    df["_sym"] = mapped
    df = df[df["_sym"].astype(str).str.len() > 0].copy()
    df["_mean"] = df.drop(columns=["_sym"]).mean(axis=1)
    df = df.sort_values("_mean", ascending=False).drop_duplicates("_sym", keep="first")
    df = df.set_index("_sym").drop(columns=["_mean"])
    df.index.name = "gene"
    return df


def compute_gene_length_imbalance(expr: pd.DataFrame, ann_df: Optional[pd.DataFrame] = None) -> pd.Series:
    """Compute Long-Gene Transcriptional Imbalance (GLTI) proxy per sample (Stoeger Nat Aging 2022).

    Defined as Spearman rho between per-gene z-scored expression (within sample relative to cohort median
    or directly log-expression rank) and log10(genomic gene length bp) across expressed protein-coding genes.
    More negative values indicate steeper age-associated long-gene transcriptional decay.
    """
    from scipy.stats import spearmanr

    if ann_df is None:
        ann_df = load_grch38_gene_annotations()
    pc = ann_df[ann_df["biotype"] == "protein_coding"].drop_duplicates("hgnc_symbol")
    sym2len = dict(zip(pc["hgnc_symbol"], np.log10(pc["gene_length_bp"].clip(lower=100))))
    common = [g for g in expr.index if g in sym2len]
    if len(common) < 500:
        return pd.Series(np.nan, index=expr.columns, name="glti_rho")
    sub = expr.loc[common]
    # Center each gene across cohort median to isolate relative long-vs-short gene imbalance per sample
    rel = sub.sub(sub.median(axis=1), axis=0)
    lengths = np.array([sym2len[g] for g in common], dtype=np.float64)
    out = {}
    for col in rel.columns:
        v = rel[col].to_numpy(dtype=np.float64)
        mask = np.isfinite(v)
        if mask.sum() > 200:
            rho, _ = spearmanr(v[mask], lengths[mask])
            out[col] = float(rho)
        else:
            out[col] = np.nan
    return pd.Series(out, name="glti_rho")


def compute_transcriptional_entropy(expr: pd.DataFrame, top_n: int = 2000) -> pd.Series:
    """Normalized Shannon entropy across top variable/expressed genes (transcriptional noise proxy)."""
    sub = expr.copy()
    if len(sub) > top_n:
        var_genes = sub.var(axis=1).nlargest(top_n).index
        sub = sub.loc[var_genes]
    arr = np.clip(sub.to_numpy(dtype=np.float64), 0.0, None)
    # Shift to positive linear-like weights if already log2
    weights = np.expm1(np.clip(arr * np.log(2.0), 0.0, 20.0))
    col_sums = np.maximum(weights.sum(axis=0, keepdims=True), 1e-12)
    p = weights / col_sums
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=0) / np.log(weights.shape[0])
    return pd.Series(ent, index=expr.columns, name="tx_entropy")
