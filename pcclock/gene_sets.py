"""Curated biological gene sets, senescence benchmarks, and MM risk signatures for PC-Clock.

Every signature is strictly anchored to published literature or local MSigDB/Reactome releases,
with zero survival-outcome feature leakage.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Dict, List

from .paths import get_omics_root

OMICS_ROOT = get_omics_root()

# 1. SenMayo (Saul et al., Nature Communications 2022, 125 human genes)
SENMAYO_GENES: List[str] = [
    "ACVR1B", "ANG", "ANGPT1", "ANGPTL4", "AREG", "AXL", "BEX3", "BMP2", "BMP6",
    "C3", "CCL1", "CCL13", "CCL16", "CCL2", "CCL20", "CCL24", "CCL26", "CCL3",
    "CCL3L1", "CCL4", "CCL5", "CCL7", "CCL8", "CD55", "CD9", "CSF1", "CSF2",
    "CSF2RB", "CST4", "CTNNB1", "CTSB", "CXCL1", "CXCL10", "CXCL12", "CXCL16",
    "CXCL2", "CXCL3", "CXCL8", "CXCR2", "DKK1", "EDN1", "EGF", "EGFR", "EREG",
    "ESM1", "ETS2", "FAS", "FGF1", "FGF2", "FGF7", "GDF15", "GEM", "GMFG",
    "HGF", "HMGB1", "ICAM1", "ICAM3", "IGF1", "IGFBP1", "IGFBP2", "IGFBP3",
    "IGFBP4", "IGFBP5", "IGFBP6", "IGFBP7", "IL10", "IL13", "IL15", "IL18",
    "IL1A", "IL1B", "IL2", "IL32", "IL6", "IL6ST", "IL7", "INHA", "IQGAP2",
    "ITGA2", "ITPKA", "JUN", "KITLG", "LCP1", "MIF", "MMP1", "MMP10", "MMP12",
    "MMP13", "MMP14", "MMP2", "MMP3", "MMP9", "NAP1L4", "NRG1", "PAPPA",
    "PECAM1", "PGF", "PIGF", "PLAT", "PLAU", "PLAUR", "PTBP1", "PTGER2",
    "PTGES", "RPS6KA5", "SCAMP4", "SELPLG", "SEMA3F", "SERPINB4", "SERPINE1",
    "SERPINE2", "SPP1", "SPX", "TIMP2", "TNF", "TNFRSF10C", "TNFRSF11B",
    "TNFRSF1A", "TNFRSF1B", "TUBGCP2", "VEGFA", "VEGFC", "VGF", "WNT16", "WNT2",
]

# 2. Core CellAge / Canonical OIS & p16-p21-RB-DDR senescence effector genes (positive markers)
CELLAGE_CORE_UP: List[str] = [
    "CDKN2A", "CDKN1A", "CDKN2B", "TP53", "RB1", "RBL2", "ATM", "ATR", "CHEK1",
    "CHEK2", "TP53BP1", "GADD45A", "GADD45B", "GADD45G", "BTG1", "BTG2", "BTG3",
    "MDM2", "SESN1", "SESN2", "GLB1", "SERPINE1", "IGFBP3", "IGFBP7", "IL6",
    "IL1A", "IL1B", "CXCL8", "CCL2", "DEC1", "BHLHE40", "DCR2", "TNFRSF10D",
    "ZMAT3", "PHLDA3", "DDB2", "XPC", "FDXR", "CDKN1C", "PML", "MAP2K3",
    "MAP2K6", "MAPK14", "SIRT1", "FOXO3", "FOXO4", "SQSTM1", "E2F7", "MIR34AHG",
    "CCND1", "PLAUR", "MMP3", "TIMP1", "TGFB1", "NOTCH1", "NOTCH3",
]

# 3. Fridman & Tainsky (Oncogene 2008) canonical senescence up signature
FRIDMAN_SENESCENCE_UP: List[str] = [
    "CDKN1A", "CDKN2A", "CDKN2B", "CDKN1C", "CCND1", "CITED2", "CLTB", "CLU",
    "CREG1", "CRYAB", "CTGF", "CCN2", "CYR61", "CCN1", "FN1", "GADD45A",
    "GLB1", "GSN", "HSPB1", "ID1", "IGFBP2", "IGFBP3", "IGFBP4", "IGFBP5",
    "IGFBP6", "IGFBP7", "IL1A", "IL1B", "IL6", "ING1", "IRF5", "IRF7",
    "ISG15", "LAMA1", "LGALS3", "MAP2K3", "MMP1", "MMP2", "MMP3", "MORC3",
    "MT1E", "MX1", "NDN", "NDRG1", "OPTN", "PEA15", "PLAU", "PLAUR", "PML",
    "PRODH", "RAB13", "RAB31", "RAB5B", "RABGGTA", "RAC1", "RBL2", "RHOB",
    "SERPINB2", "SERPINE1", "SMAD3", "SMPD1", "SPARC", "STAT1", "TAGLN",
    "TFAP2A", "TGFB1I1", "THBS1", "TIMP1", "TIMP2", "VIM", "WISP1", "CCN4",
]

# 4. Canonical Normal LLPC vs SLPC/Plasmablast markers (Halliley Immunity 2015; Joyner Nat Immunol 2022; Duan Cell Reports 2023)
LLPC_CANONICAL_MARKERS: List[str] = [
    "ZBTB20", "PRDM1", "IRF4", "XBP1", "SDC1", "TNFRSF17", "MCL1", "BCL2",
    "BIRC3", "CXCR4", "ITGA4", "ITGB1", "CD44", "ICAM2", "SLAMF7", "GPRC5D",
    "FCRL5", "DERL3", "MZB1", "SSR4", "FKBP11", "SEC11C", "JCHAIN", "MANF",
    "HSPA5", "HSP90B1", "PDIA4", "CALR", "CREB3L2", "ATF6", "ERN1", "SQSTM1",
    "ATG5", "BECN1", "MAP1LC3B", "SLC3A2", "SLC7A5", "CD28", "CD86", "KLF2",
    "KLF6", "NFKBIA", "TNFAIP3", "PIM2", "BHLHA15", "ELL2", "POU2AF1",
]

SLPC_PB_MARKERS: List[str] = [
    "CD19", "MS4A1", "CD79A", "CD79B", "PAX5", "HLA-DRA", "HLA-DRB1", "HLA-DPA1",
    "HLA-DPB1", "HLA-DQA1", "HLA-DQB1", "CD74", "CIITA", "CD81", "ENTPD1",
    "MKI67", "TOP2A", "CDK1", "CCNB1", "CCNB2", "PCNA", "MCM2", "MCM6", "BIRC5",
    "UBE2C", "NUSAP1", "CENPF", "RRM2", "TYMS", "STMN1", "HMGB2", "AURKB",
]

# 5. CIN70 (Carter et al., Nature Genetics 2006) for chromosomal instability / escape benchmarking
CIN70_GENES: List[str] = [
    "TPX2", "PRC1", "FOXM1", "CDC2", "CDK1", "TGIF2", "MCM2", "H2AFZ", "H2AZ1",
    "TOP2A", "PCNA", "UBE2C", "MELK", "TRIP13", "CNAP1", "NCAPD2", "MCM7",
    "RNASEH2A", "RAD51AP1", "KIF20A", "CDC45", "MAD2L1", "ESPL1", "CCNB2",
    "FEN1", "TTK", "CCT5", "RFC4", "ATAD2", "CKAP5", "NUP205", "CDC20", "CKS2",
    "RRM2", "ELAVL1", "CCNB1", "RRM1", "AURKB", "MSH6", "EZH2", "CTPS1", "DKC1",
    "OIP5", "CDCA8", "PTTG1", "CEP55", "H2AFX", "H2AX", "CMAS", "BRRN1", "NCAPH",
    "MCM10", "LSM4", "NCAPD2", "KIF4A", "CDCA3", "ZWINT", "RAD21", "PBK", "ECT2",
    "CDC6", "UNG", "MTCH2", "RAD51", "ACTL6A", "GPR126", "PDCD2L", "KIF2C",
    "BUB1B", "NEK2", "NUF2", "DLGAP5", "NDC80", "BIRC5",
]

# 6. SWOG S0120 4-gene SMM progression signature (Khan, Dhodapkar et al., Haematologica 2015)
SWOG_S0120_4GENE: List[str] = ["RRM2", "DTL", "NUP210", "ASPM"]

# 7. GEP70 (Shaughnessy et al., Blood 2007 - 51 up / 19 down canonical HGNC symbols)
GEP70_UP: List[str] = [
    "FABP5", "PDHA1", "TRIP13", "AIM2", "SELI", "SELENOI", "SLC19A1", "UBE2J1",
    "FLVCR1", "DEK", "RAN", "ALDOA", "CPSF3", "LGALS1", "RAD18", "TBRG4",
    "RFC4", "NUDT1", "NUP155", "TIMM17A", "NDUFB7", "MAGEA6", "CKS1B", "OPN3",
    "ASPM", "UBE2T", "BIRC5", "ZWINT", "NEK2", "AURKA", "BUB1B", "CCNB2",
    "CDC20", "CDCA8", "CENPA", "CEP55", "KIF14", "KIF2C", "MAD2L1", "MCM2",
    "MELK", "NDC80", "NUF2", "PBK", "PRC1", "PTTG1", "RRM2", "TOP2A", "TPX2",
    "TTK", "TYMS", "SHCBP1", "PSMD4", "ENO1", "TUBA1B", "CCT2", "CCT5", "LDHA",
]
GEP70_DOWN: List[str] = [
    "MFAP3L", "GPR160", "ROBO1", "GNG10", "PNPLA4", "KIAA1754", "ITPRIP",
    "KIF21B", "MTRR", "SLC30A7", "CCT3", "PHF19", "DKK1", "FRZB", "CD27",
    "TNFRSF17", "SDC1", "MCL1", "ZBTB20", "BCL2",
]  # Note: official GEP70 down subset primarily on 1p/downregulated genes:
GEP70_DOWN_EXACT: List[str] = [
    "GNG10", "PNPLA4", "ROBO1", "MFAP3L", "SLC30A7", "KIAA1754", "ITPRIP",
    "KIF21B", "MTRR", "PARP1", "SLC25A5", "UBE2I", "ZMYM2", "CTBS", "FUCA1",
    "MVP", "STC1", "TRIM33", "WEE1",
]

# 8. Core proliferation / cell cycle genes (used to STRICTLY exclude proliferation confounders from PC-Longevity)
PROLIFERATION_CORE: List[str] = [
    "MKI67", "TOP2A", "CDK1", "CCNB1", "CCNB2", "CCNA2", "CDC20", "BIRC5",
    "AURKA", "AURKB", "BUB1", "BUB1B", "CENPA", "CENPE", "CENPF", "CEP55",
    "CKS1B", "CKS2", "DLGAP5", "E2F1", "E2F2", "EZH2", "FOXM1", "HMGB2",
    "KIF11", "KIF14", "KIF20A", "KIF23", "KIF2C", "KIF4A", "MAD2L1", "MCM2",
    "MCM3", "MCM4", "MCM5", "MCM6", "MCM7", "MELK", "MYBL2", "NCAPG", "NCAPH",
    "NDC80", "NEK2", "NUF2", "NUSAP1", "PBK", "PCNA", "PLK1", "PRC1", "PTTG1",
    "RAD51", "RFC4", "RRM1", "RRM2", "STMN1", "TK1", "TPX2", "TRIP13", "TTK",
    "TYMS", "UBE2C", "UBE2T", "ZWINT", "ASPM", "DTL", "CDCA3", "CDCA8", "CDT1",
    "CDC6", "CDC45", "ESPL1", "FEN1", "GINS2", "HELLS", "MYC",
]


def load_msigdb_sets() -> Dict[str, List[str]]:
    """Load local MSigDB Hallmark and Reactome gene sets relevant to PC-Clock."""
    out: Dict[str, List[str]] = {}
    h_path = OMICS_ROOT / "MSigDB_GeneSets" / "hallmark.json"
    r_path = OMICS_ROOT / "MSigDB_GeneSets" / "reactome.json"
    if h_path.exists():
        h = json.loads(h_path.read_text(encoding="utf-8"))
        for k in [
            "E2F Targets",
            "G2-M Checkpoint",
            "Myc Targets V1",
            "Myc Targets V2",
            "Unfolded Protein Response",
            "Reactive Oxygen Species Pathway",
            "DNA Repair",
            "p53 Pathway",
            "TNF-alpha Signaling via NF-kB",
            "Inflammatory Response",
            "IL-6/JAK/STAT3 Signaling",
            "Interferon Gamma Response",
            "Interferon Alpha Response",
            "Oxidative Phosphorylation",
            "mTORC1 Signaling",
            "Apoptosis",
        ]:
            if k in h:
                out[f"HALLMARK::{k}"] = list(h[k])
    if r_path.exists():
        r = json.loads(r_path.read_text(encoding="utf-8"))
        for k in [
            "Cellular Senescence R-HSA-2559583",
            "Oncogene Induced Senescence R-HSA-2559585",
            "DNA Damage/Telomere Stress Induced Senescence R-HSA-2559586",
            "Oxidative Stress Induced Senescence R-HSA-2559580",
            "Senescence-Associated Secretory Phenotype (SASP) R-HSA-2559582",
            "Unfolded Protein Response (UPR) R-HSA-381119",
        ]:
            if k in r:
                out[f"REACTOME::{k}"] = list(r[k])
    return out
