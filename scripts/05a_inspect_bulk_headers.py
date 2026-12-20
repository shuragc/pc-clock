#!/usr/bin/env python3
"""Quickly inspect metadata headers of all downloaded bulk GEO cohorts on D:\\omics_data_repos."""
import gzip
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pcclock.paths import get_omics_root

OMICS_ROOT = get_omics_root()

for gse in ["GSE5900", "GSE6477", "GSE47552", "GSE24080", "GSE136337", "GSE9782"]:
    p = OMICS_ROOT / gse
    mats = sorted(p.rglob("*series_matrix*.gz"))
    print(f"\n=== {gse}: {[m.name for m in mats]} ===")
    for m in mats[:1]:
        with gzip.open(m, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith(("!Series_platform_id", "!Sample_title", "!Sample_source_name_ch1", "!Sample_characteristics_ch1")):
                    parts = [x.strip('"') for x in line.rstrip("\n").split("\t")]
                    tag = parts[0]
                    vals = parts[1:]
                    uniq = pd.Series(vals).value_counts().head(5).to_dict()
                    print(f"  {tag} (n={len(vals)}): {uniq}")
                elif line.startswith("!series_matrix_table_begin"):
                    hdr = fh.readline().strip().split("\t")
                    r1 = fh.readline().strip().split("\t")
                    print(f"  Table cols={len(hdr)}, probe1={r1[0]}, vals={r1[1:4]}")
                    break
