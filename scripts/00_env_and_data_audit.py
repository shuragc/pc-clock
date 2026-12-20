#!/usr/bin/env python3
"""Step 0: Environment, package, and local dataset audit for 2026-45 mm molecular clock (Branch 2)."""
import importlib
import gzip
import os
from pathlib import Path
import pandas as pd

OMICS_ROOT = Path(os.environ.get("OMICS_DATA_ROOT", r"C:\omics_data_repos"))
POOL_ROOT = Path(os.environ.get("AG_DATA_POOL", r"C:\AG_data_pool")) / "2026-45_mm_molecular_clock"
PROJECT_ROOT = Path(__file__).resolve().parents[1]

print(f"PROJECT_ROOT: {PROJECT_ROOT}")
print(f"OMICS_ROOT  : {OMICS_ROOT} (exists={OMICS_ROOT.exists()})")
print(f"POOL_ROOT   : {POOL_ROOT}")

print("\n=== PYTHON PACKAGES ===")
pkgs = [
    "numpy", "scipy", "pandas", "sklearn", "statsmodels", "lifelines",
    "scanpy", "anndata", "matplotlib", "seaborn", "igraph", "leidenalg",
    "gseapy", "requests", "openpyxl", "pyarrow", "rdata", "pyreadr", "umap"
]
for p in pkgs:
    try:
        m = importlib.import_module(p)
        print(f"  [OK]   {p:14s} {getattr(m, '__version__', '?')}")
    except Exception:
        print(f"  [MISS] {p:14s}")

def inspect_soft_or_matrix(gz_path, label):
    print(f"\n=== {label}: {gz_path.name} ===")
    if not gz_path.exists():
        print("  NOT FOUND")
        return
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        chars = {}
        titles = []
        for line in fh:
            if line.startswith("!Series_title"):
                print("  Title:", line.strip()[:140])
            elif line.startswith("!Sample_title"):
                parts = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                titles = parts
                print(f"  N_samples: {len(parts)} | first 6: {parts[:6]}")
            elif line.startswith("!Sample_characteristics_ch1"):
                parts = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                key = parts[0].split(":")[0] if parts and ":" in parts[0] else "char"
                uniq = pd.Series(parts).value_counts().head(6).to_dict()
                print(f"  Char[{key}]: {uniq}")
            elif line.startswith("!series_matrix_table_begin"):
                break

inspect_soft_or_matrix(OMICS_ROOT / "GSE175384" / "非测序数据" / "GSE175384_series_matrix.txt.gz", "GSE175384")
inspect_soft_or_matrix(OMICS_ROOT / "GSE117847" / "测序数据" / "GSE117847_series_matrix.txt.gz", "GSE117847")

# GSE175384 clinical table & counts
clin175 = OMICS_ROOT / "GSE175384" / "非测序数据" / "GSE175384_GEO_clinical_table.tsv"
if clin175.exists():
    df = pd.read_csv(clin175, sep="\t")
    print("\n=== GSE175384 clinical table ===", df.shape)
    print("  Cols:", list(df.columns))
    for c in df.columns:
        if df[c].nunique() <= 15:
            print(f"  {c}: {df[c].value_counts(dropna=False).to_dict()}")

cnt175 = OMICS_ROOT / "GSE175384" / "测序数据" / "GSE175384_Counts.txt.gz"
if cnt175.exists():
    df_c = pd.read_csv(cnt175, sep="\t", nrows=5)
    print("  Counts cols (first 10):", list(df_c.columns[:10]), "total cols:", df_c.shape[1])

# GSE116324
clin116 = OMICS_ROOT / "GSE116324" / "非测序数据" / "GSE116324_GEO_clinical_table.tsv"
if clin116.exists():
    df = pd.read_csv(clin116, sep="\t")
    print("\n=== GSE116324 clinical table ===", df.shape)
    print("  Cols:", list(df.columns))
    print(df.head(3).to_string())

# GSE117156 metadata
meta117 = OMICS_ROOT / "GSE117156" / "非测序数据" / "GSE117156_metadata.txt.gz"
if meta117.exists():
    df = pd.read_csv(meta117, sep="\t")
    print("\n=== GSE117156 metadata ===", df.shape)
    print("  Cols:", list(df.columns))
    for c in df.columns:
        if df[c].nunique() <= 20:
            print(f"  {c}: {df[c].value_counts(dropna=False).to_dict()}")

# GSE293872 file listing
p293 = OMICS_ROOT / "GSE293872"
if p293.exists():
    all_f = sorted([str(x.relative_to(p293)) for x in p293.rglob("*") if x.is_file()])
    print(f"\n=== GSE293872 ({len(all_f)} files) ===")
    for f in all_f:
        print(" ", f)

# GSE118900
p118 = OMICS_ROOT / "GSE118900"
if p118.exists():
    all_f = sorted([str(x.relative_to(p118)) for x in p118.rglob("*") if x.is_file()])
    print(f"\n=== GSE118900 ({len(all_f)} files) ===")
    for f in all_f:
        print(" ", f)

# DepMap Model.csv count of Multiple Myeloma cell lines
mod_csv = OMICS_ROOT / "DepMap_26Q1" / "Model.csv"
if mod_csv.exists():
    dfm = pd.read_csv(mod_csv)
    mm_mask = dfm.apply(lambda col: col.astype(str).str.contains("Myeloma|Plasma Cell", case=False, na=False)).any(axis=1)
    print(f"\n=== DepMap_26Q1 MM/Plasma cell lines: {mm_mask.sum()} ===")
    cols_show = [c for c in ["ModelID", "StrippedCellLineName", "OncotreePrimaryDisease", "OncotreeSubtype", "PrimaryOrMetastasis"] if c in dfm.columns]
    print(dfm.loc[mm_mask, cols_show].head(15).to_string(index=False))

# Check Epigenetic_Clocks_Ref target_clock_cpgs.txt
cpg_txt = OMICS_ROOT / "Epigenetic_Clocks_Ref" / "非测序数据" / "target_clock_cpgs.txt"
if cpg_txt.exists():
    lines = cpg_txt.read_text(encoding="utf-8", errors="replace").splitlines()
    print(f"\n=== Epigenetic_Clocks_Ref target_clock_cpgs.txt: {len(lines)} lines, head={lines[:5]} ===")
