#!/usr/bin/env python3
"""Inspect detailed metadata of already-local datasets so WP1-WP5 pipelines are exact."""
import gzip
import os
from pathlib import Path
import pandas as pd

OMICS_ROOT = Path(os.environ.get("OMICS_DATA_ROOT", r"C:\omics_data_repos"))

# 1. GSE175384 sample titles & subtype labels
print("=== 1. GSE175384 sample titles ===")
clin175 = pd.read_csv(OMICS_ROOT / "GSE175384" / "非测序数据" / "GSE175384_GEO_clinical_table.tsv", sep="\t")
for diag, grp in clin175.groupby("char_diagnosis"):
    print(f"  {diag} (n={len(grp)}): titles sample = {grp['Sample_title'].tolist()[:10]}")

# Check counts file columns vs Sample_title
cnt175 = pd.read_csv(OMICS_ROOT / "GSE175384" / "测序数据" / "GSE175384_Counts.txt.gz", sep="\t", nrows=3)
print("  Counts first 15 cols:", list(cnt175.columns[:15]))
print("  Counts last 15 cols :", list(cnt175.columns[-15:]))

# 2. GSE117847 platform & samples
print("\n=== 2. GSE117847 details ===")
with gzip.open(OMICS_ROOT / "GSE117847" / "测序数据" / "GSE117847_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as fh:
    for line in fh:
        if line.startswith(("!Series_platform_id", "!Sample_geo_accession", "!Sample_title", "!Sample_characteristics_ch1")):
            parts = line.rstrip("\n").split("\t")
            print(f"  {parts[0]}: {parts[1:7]}")
        elif line.startswith("!series_matrix_table_begin"):
            hdr = fh.readline().strip().split("\t")
            row1 = fh.readline().strip().split("\t")
            print(f"  Table cols={len(hdr)}, first probe={row1[0]}, vals={row1[1:5]}")
            break

# 3. GSE117156 supplementary_tables.xlsx sheets & sample mapping
print("\n=== 3. GSE117156 supplementary_tables.xlsx ===")
xl_path = OMICS_ROOT / "GSE117156" / "非测序数据" / "supplementary_tables.xlsx"
if xl_path.exists():
    xl = pd.ExcelFile(xl_path)
    print("  Sheets:", xl.sheet_names)
    for sh in xl.sheet_names[:4]:
        df = xl.parse(sh, nrows=8)
        print(f"  Sheet[{sh}] shape>={df.shape}, cols={list(df.columns[:8])}")
        print(df.head(3).to_string())

# 4. GSE120221 series_matrix donor ages
print("\n=== 4. GSE120221 donor metadata ===")
with gzip.open(OMICS_ROOT / "GSE120221" / "非测序数据" / "GSE120221_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as fh:
    for line in fh:
        if line.startswith(("!Sample_title", "!Sample_characteristics_ch1")):
            parts = [x.strip('"') for x in line.rstrip("\n").split("\t")]
            print(f"  {parts[0]}: {parts[1:10]}")

# 5. GSE293872 series_matrix
print("\n=== 5. GSE293872 metadata ===")
with gzip.open(OMICS_ROOT / "GSE293872" / "非测序数据" / "GSE293872_series_matrix.txt.gz", "rt", encoding="utf-8", errors="replace") as fh:
    for line in fh:
        if line.startswith(("!Sample_title", "!Sample_characteristics_ch1")):
            parts = [x.strip('"') for x in line.rstrip("\n").split("\t")]
            print(f"  {parts[0]}: {parts[1:12]}")

# 6. GSE118900 clinical table
print("\n=== 6. GSE118900 clinical ===")
clin118 = pd.read_csv(OMICS_ROOT / "GSE118900" / "非测序数据" / "GSE118900_GEO_clinical_table.tsv", sep="\t")
print("  Shape:", clin118.shape, "Cols:", list(clin118.columns))
for c in clin118.columns:
    if c.startswith("char_"):
        print(f"  {c}: {clin118[c].value_counts().head(8).to_dict()}")

# 7. MSigDB_GeneSets contents
print("\n=== 7. MSigDB_GeneSets & GEO_GPL_Annotations ===")
for d in ["MSigDB_GeneSets", "GEO_GPL_Annotations", "GPL570", "GPL96", "GPL6244", "GPL23126"]:
    p = OMICS_ROOT / d
    if p.exists():
        fs = [x.name for x in p.rglob("*") if x.is_file()][:8]
        print(f"  {d}: {fs}")
