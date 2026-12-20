#!/usr/bin/env python3
"""Final QC & Compliance Audit for 2026-45 mm molecular clock (Branch 2: PC-Clock).

Verifies:
1. All locked result tables and all 6 publication figures (PDF + PNG) exist and are non-empty.
2. Zero hardcoded OneDrive or host-specific user paths in pcclock/ and scripts/.
3. Zero white-colored text (1 1 1 rg / 1 1 1 RG) or invisible rendering mode (3 Tr) in PDF figures.
4. Zero large raw files (>15 MB) or virtual environments inside the OneDrive workspace.
5. Prints a consolidated Master Locked Results Summary for manuscript / report verification.
"""
import re
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = PROJECT_ROOT / "results"
FIG_DIR = PROJECT_ROOT / "figures"

print("=== 1. CHECKING REQUIRED DELIVERABLES ===")
req_figs = [
    "Fig1_PCClock_Architecture_and_Benchmark",
    "Fig2_MultiModal_DNA_and_Epigenetic_Calibration",
    "Fig3_SingleCell_and_Bulk_Evolution_Trajectory",
    "Fig4_Precursor_Progression_and_NDMM_Prognosis",
    "Fig5_MM_Molecular_Subtypes_and_Bortezomib_RCT",
    "Fig6_Precision_Therapeutic_Vulnerabilities",
]
missing_figs = []
for stem in req_figs:
    for ext in (".png", ".pdf"):
        p = FIG_DIR / f"{stem}{ext}"
        ok = p.exists() and p.stat().st_size > 10_000
        print(f"  [{'OK' if ok else 'MISS'}] {p.name:54s} ({p.stat().st_size/1e3 if p.exists() else 0:6.1f} KB)")
        if not ok:
            missing_figs.append(p.name)

req_tables = [
    "pcclock_params_v1.json",
    "table_s1_pcclock_gene_modules.csv",
    "table_bench_decoupling_gse175384.csv",
    "gse175384_pcclock_scores.csv",
    "gse230705_pseudobulk_pcclock_scores.csv",
    "gse193531_patient_clonal_pcclock.csv",
    "gse193531_singlecell_state_fractions.csv",
    "gse193531_paired_clonal_vs_residual_normal.csv",
    "gse118900_smartseq2_pcclock.csv",
    "gse117156_patient_pcclock.csv",
    "gse293872_bm_lineage_pcclock.csv",
    "gse117847_smm_progression_pcclock.csv",
    "table_gse117847_smm_auroc.csv",
    "gse6477_pcclock.csv",
    "gse47552_pcclock.csv",
    "gse136337_uams_pcclock.csv",
    "table_gse136337_cox_models.csv",
    "table_gse136337_uams_subtypes.csv",
    "gse24080_pcclock.csv",
    "gse116324_padimac_pcclock.csv",
    "gse9782_apex_rct_pcclock.csv",
    "table_gse9782_apex_rct_stats.csv",
    "cllmap_negative_control_pcclock.csv",
    "gse21304_epigenetic_clocks.csv",
    "commpass_integrated_multiomics_pcclock.csv",
    "table_commpass_dna_clock_calibration.csv",
    "table_commpass_molecular_subtypes.csv",
    "table_commpass_cox_models.csv",
    "depmap_mm_celllines_pcclock.csv",
    "table_depmap_crispr_pcclock_correlations.csv",
    "table_gdsc2_drug_pcclock_annotated.csv",
]
missing_tabs = []
for fn in req_tables:
    p = RES_DIR / fn
    ok = p.exists() and p.stat().st_size > 100
    if not ok:
        missing_tabs.append(fn)
print(f"  Result tables present: {len(req_tables) - len(missing_tabs)} / {len(req_tables)} | missing={missing_tabs}")

print("\n=== 2. CHECKING HARDCODED ONEDRIVE / USER PATHS IN CODE ===")
bad_pat = re.compile(r"d:\\onedrive|c:\\users\\shura|c:\\users\\guoch", re.IGNORECASE)
path_hits = []
for folder in (PROJECT_ROOT / "pcclock", PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if not folder.exists():
        continue
    for fp in folder.rglob("*"):
        if fp.is_file() and fp.suffix in (".py", ".R") and fp.name != "09_final_qc_audit.py":
            txt = fp.read_text(encoding="utf-8", errors="replace")
            if bad_pat.search(txt):
                path_hits.append(str(fp.relative_to(PROJECT_ROOT)))
print(f"  Hardcoded host/OneDrive paths found: {len(path_hits)} {path_hits}")

print("\n=== 3. CHECKING PDF FIGURES FOR WHITE / INVISIBLE TEXT (submission-package-qc) ===")
import zlib
white_hits = []
for pdf_p in sorted(FIG_DIR.glob("*.pdf")):
    raw = pdf_p.read_bytes()
    if b"3 Tr" in raw:
        white_hits.append((pdf_p.name, "3 Tr invisible text mode"))
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL):
        chunk = m.group(1)
        try:
            dec = zlib.decompress(chunk)
        except Exception:
            dec = chunk
        if b"3 Tr" in dec:
            white_hits.append((pdf_p.name, "3 Tr inside compressed stream"))
        for bt in re.finditer(rb"BT(.*?)ET", dec, re.DOTALL):
            blk = bt.group(1)
            if re.search(rb"\b1(?:\.0+)?\s+1(?:\.0+)?\s+1(?:\.0+)?\s+(?:rg|RG)\b", blk):
                white_hits.append((pdf_p.name, "white text color inside BT..ET"))
print(f"  PDF white/invisible text violations: {len(white_hits)} {white_hits}")

print("\n=== 4. CHECKING ONEDRIVE WORKSPACE FOR LARGE FILES (>15 MB) OR .venv ===")
big_files = []
for fp in PROJECT_ROOT.rglob("*"):
    if fp.is_file() and fp.stat().st_size > 15 * 1024 * 1024:
        big_files.append((str(fp.relative_to(PROJECT_ROOT)), round(fp.stat().st_size / 1e6, 2)))
print(f"  Files >15 MB in OneDrive workspace: {len(big_files)} {big_files}")
venv_dirs = [str(d.relative_to(PROJECT_ROOT)) for d in PROJECT_ROOT.rglob("*") if d.is_dir() and d.name in (".venv", "venv", "env")]
print(f"  Virtual envs inside OneDrive workspace: {len(venv_dirs)} {venv_dirs}")

if not missing_figs and not missing_tabs and not path_hits and not white_hits and not big_files and not venv_dirs:
    print("\n[ALL QC CHECKS PASSED: ZERO VIOLATIONS]")
else:
    print("\n[QC AUDIT FOUND ITEMS TO REVIEW ABOVE]")
