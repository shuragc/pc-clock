#!/usr/bin/env python3
"""Quickly inspect GSE230705 (.h5), GSE193531 (UMI CSV), and GSE21304 (methylation) formats."""
import gzip
import os
from pathlib import Path
import pandas as pd
import scanpy as sc

OMICS_ROOT = Path(os.environ.get("OMICS_DATA_ROOT", r"C:\omics_data_repos"))

# 1. GSE230705 test reading first h5
p230 = OMICS_ROOT / "GSE230705" / "测序数据"
h5s = sorted(p230.glob("*.h5"))
print(f"=== 1. GSE230705: {len(h5s)} h5 files ===")
if h5s:
    ad = sc.read_10x_h5(h5s[0])
    print("  First h5:", h5s[0].name, "shape:", ad.shape, "var_names[:5]:", list(ad.var_names[:5]))
    # Check MT gene count in GSE230705
    mt = [g for g in ad.var_names if str(g).startswith("MT-")]
    print("  MT genes:", len(mt), mt[:6])

# 2. GSE193531 UMI CSV + series matrix
p193_mat = OMICS_ROOT / "GSE193531" / "测序数据" / "GSE193531_umi-count-matrix.csv.gz"
p193_sm = OMICS_ROOT / "GSE193531" / "非测序数据" / "GSE193531_series_matrix.txt.gz"
print("\n=== 2. GSE193531 ===")
if p193_mat.exists():
    with gzip.open(p193_mat, "rt", encoding="utf-8", errors="replace") as fh:
        hdr = fh.readline().strip().split(",")
        r1 = fh.readline().strip().split(",")
    print(f"  UMI CSV: n_cols={len(hdr)}, first 8 cols={hdr[:8]}, r1[:5]={r1[:5]}")
if p193_sm.exists():
    with gzip.open(p193_sm, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(("!Sample_title", "!Sample_characteristics_ch1")):
                parts = [x.strip('"') for x in line.rstrip("\n").split("\t")]
                print(f"  {parts[0]}: n={len(parts)-1} | first 8={parts[1:9]}")

# 3. GSE21304 methylation
p213 = OMICS_ROOT / "GSE21304" / "测序数据" / "GSE21304_series_matrix.txt.gz"
print("\n=== 3. GSE21304 Methylation ===")
if p213.exists():
    with gzip.open(p213, "rt", encoding="utf-8", errors="replace") as fh:
        probes = []
        in_tbl = False
        for line in fh:
            if line.startswith(("!Series_platform_id", "!Sample_title", "!Sample_characteristics_ch1", "!Sample_source_name_ch1")):
                parts = [x.strip('"') for x in line.rstrip("\n").split("\t")]
                print(f"  {parts[0]}: n={len(parts)-1} | uniq={pd.Series(parts[1:]).value_counts().head(8).to_dict()}")
            elif line.startswith("!series_matrix_table_begin"):
                in_tbl = True
                fh.readline()
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_tbl:
                probes.append(line.split("\t", 1)[0].strip('"'))
    print(f"  Total methylation probes: {len(probes)}, first 5={probes[:5]}")
    # Check overlap with epiCMIT and epiTOC2
    pool = Path(os.environ.get("AG_DATA_POOL", r"C:\AG_data_pool")) / "2026-45_mm_molecular_clock" / "epigenetic_clocks_ref"
    pset = set(probes)
    for fn, col in [
        ("EpiCMITcpgs_epiCMIT.df.csv", "probe"),
        ("dataETOC2_dataETOC2.l_epiTOC2.csv", "probe"),
        ("dataETOC2_dataETOC2.l_epiTOC.csv", "value"),
        ("dataETOC3_dataETOC3.l_epiTOC3.csv", "probe"),
        ("Replitali_replitali.cpg.v.csv", "value"),
    ]:
        fp = pool / fn
        if fp.exists():
            df = pd.read_csv(fp)
            cpgs = set(df[col].astype(str))
            print(f"  Overlap with {fn}: {len(pset & cpgs)} / {len(cpgs)}")
