#!/usr/bin/env python3
"""Build fast GRCh38 Ensembl-to-HGNC symbol & genomic gene-length lookup table in AG_data_pool."""
import os
import re
from pathlib import Path
import pandas as pd

OMICS_ROOT = Path(os.environ.get("OMICS_DATA_ROOT", r"C:\omics_data_repos"))
POOL_ROOT = Path(os.environ.get("AG_DATA_POOL", r"C:\AG_data_pool")) / "2026-45_mm_molecular_clock"
POOL_ROOT.mkdir(parents=True, exist_ok=True)

out_path = POOL_ROOT / "gene_annotations_grch38.tsv.gz"
if out_path.exists() and out_path.stat().st_size > 10000:
    df = pd.read_csv(out_path, sep="\t")
    print(f"[SKIP] {out_path} already exists: {df.shape}")
    raise SystemExit(0)

gtf_path = OMICS_ROOT / "Ensembl_GRCh38_96" / "非测序数据" / "Homo_sapiens.GRCh38.96.chr.gtf"
print(f"Parsing gene entries from {gtf_path} ...")
re_gid = re.compile(r'gene_id "([^"]+)"')
re_gname = re.compile(r'gene_name "([^"]+)"')
re_gtype = re.compile(r'gene_biotype "([^"]+)"')

rows = []
with open(gtf_path, "r", encoding="utf-8", errors="replace") as fh:
    for line in fh:
        if line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 9 or parts[2] != "gene":
            continue
        chrom = parts[0]
        start, end = int(parts[3]), int(parts[4])
        attr = parts[8]
        m_id = re_gid.search(attr)
        m_nm = re_gname.search(attr)
        m_tp = re_gtype.search(attr)
        if not m_id:
            continue
        rows.append({
            "ensembl_id": m_id.group(1).split(".")[0],
            "symbol": m_nm.group(1) if m_nm else m_id.group(1),
            "biotype": m_tp.group(1) if m_tp else "",
            "chrom": chrom,
            "start": start,
            "end": end,
            "gene_length_bp": end - start + 1,
        })

df = pd.DataFrame(rows)
# Supplement alias mapping from HGNC complete set
hgnc_path = OMICS_ROOT / "HGNC_Gene_Annotation" / "hgnc_complete_set.txt"
if hgnc_path.exists():
    hgnc = pd.read_csv(hgnc_path, sep="\t", usecols=["symbol", "ensembl_gene_id", "locus_group"], low_memory=False)
    hgnc = hgnc.dropna(subset=["ensembl_gene_id"]).drop_duplicates("ensembl_gene_id")
    ens2hgnc = dict(zip(hgnc["ensembl_gene_id"], hgnc["symbol"]))
    df["hgnc_symbol"] = df["ensembl_id"].map(ens2hgnc).fillna(df["symbol"])
else:
    df["hgnc_symbol"] = df["symbol"]

df.to_csv(out_path, sep="\t", index=False)
print(f"Saved {out_path}: {df.shape} | protein_coding={(df['biotype']=='protein_coding').sum()} | MT={(df['chrom']=='MT').sum()}")
