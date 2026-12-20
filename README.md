# PC-Clock: Orthogonal Dual-Axis Plasma Cell Molecular Clock & Senescence-Escape Framework

<!-- ZENODO-DOI-BADGE:START -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25448962.svg)](https://doi.org/10.5281/zenodo.25448962)
<!-- ZENODO-DOI-BADGE:END -->

`pcclock` is a zero-outcome-leakage, cross-platform (bulk RNA-seq, microarray, and single-cell RNA-seq) computational framework that orthogonally decouples **physiological Long-Lived Plasma Cell (LLPC) quiescence (`PC_Longevity`)** from **pathological Oncogene-Induced Senescence (`PC_SenBarrier`)** and **proliferative/chromosomal-instability senescence escape (`PC_Escape`, `SEI = PC_Escape - PC_SenBarrier`)**.

## Key Features
- **Biologically Anchored & Zero Survival Leakage**: Trained strictly on FACS-purified 6-stage human normal plasma cell maturation (`GSE175384`, $n=41$) with MGUS pre-transformation preservation and healthy bone marrow chronological-age-drift filtering (`GSE120221`, ages 24–84).
- **Exact Orthogonal Decoupling**: Gene-disjoint modules (`PC_Longevity`: 140 genes; `PC_SenBarrier`: 73 genes; `PC_Escape`: 151 genes) coupled with frozen Gram-Schmidt projection (`beta = +0.5866`), eliminating the 58%–100% false-positive senescence inflation of naive signatures (`SenMayo`, `CellAge`, `Fridman`, `AntiProlif`) in healthy human CD19⁻ LLPCs.
- **Exact Python & R Parity**: Companion R implementation ([pcclock/pcclock_r.R](pcclock/pcclock_r.R)) reproduces Python scores to machine precision ($\max|\Delta| < 10^{-6}$, 100% state concordance).

## Quick Start

### Python
```python
from pathlib import Path
import pandas as pd
from pcclock import PCClockModel, PCClockParams

params = PCClockParams.load(Path("results/pcclock_params_v1.json"))
model = PCClockModel(params)
scores = model.score(expr_genes_by_samples)
```

### Command Line
```bash
python -m pcclock.cli score --input expr_matrix.tsv --output pcclock_scores.csv
```

### R
```r
source("pcclock/pcclock_r.R")
scores <- score_pcclock(expr_matrix, params_json = "results/pcclock_params_v1.json")
```

## Reproducibility
Run unit and Python-vs-R parity tests:
```bash
python tests/test_pcclock.py
```
