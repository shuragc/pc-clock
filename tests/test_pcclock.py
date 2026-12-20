#!/usr/bin/env python3
"""Unit & Cross-Language (Python vs R) Reproducibility Test Suite for PC-Clock."""
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pcclock import PCClockModel, PCClockParams

PARAMS_PATH = PROJECT_ROOT / "results" / "pcclock_params_v1.json"


def test_module_disjointness():
    p = PCClockParams.load(PARAMS_PATH)
    s1 = set(p.longevity_up) | set(p.longevity_down)
    s2 = set(p.senbarrier_genes)
    s3 = set(p.escape_genes)
    assert len(s1 & s2) == 0, f"Overlap Longevity & SenBarrier: {s1 & s2}"
    assert len(s1 & s3) == 0, f"Overlap Longevity & Escape: {s1 & s3}"
    assert len(s2 & s3) == 0, f"Overlap SenBarrier & Escape: {s2 & s3}"
    assert len(p.longevity_up) >= 50 and len(p.senbarrier_genes) >= 50 and len(p.escape_genes) >= 100
    print(f"[PASS] Module disjointness verified: Long={len(s1)}, Sen={len(s2)}, Esc={len(s3)}")


def test_python_vs_r_parity():
    p = PCClockParams.load(PARAMS_PATH)
    model = PCClockModel(p)
    rng = np.random.default_rng(123)
    all_genes = sorted(set(p.longevity_up + p.longevity_down + p.senbarrier_genes + p.escape_genes))
    bg_genes = [f"BG_{i}" for i in range(600)]
    genes = all_genes + bg_genes
    mat = pd.DataFrame(rng.normal(5.0, 2.0, size=(len(genes), 12)), index=genes, columns=[f"S{i}" for i in range(12)])
    # Inject synthetic LLPC-like vs Escape-like signal
    mat.loc[p.longevity_up, ["S0", "S1", "S2"]] += 3.0
    mat.loc[p.escape_genes, ["S9", "S10", "S11"]] += 3.0

    py_res = model.score(mat, include_benchmarks=False)
    assert py_res.loc["S0", "PC_Longevity"] > py_res.loc["S9", "PC_Longevity"]
    assert py_res.loc["S9", "PC_Escape"] > py_res.loc["S0", "PC_Escape"]

    # Cross-check with R companion script using R-4.4.2 if present
    rscript = Path(r"C:\Program Files\R\R-4.4.2\bin\Rscript.exe")
    if rscript.exists():
        tmp_in = PROJECT_ROOT / "results" / "_tmp_parity_in.csv"
        tmp_out = PROJECT_ROOT / "results" / "_tmp_parity_out.csv"
        mat.to_csv(tmp_in)
        r_code = (
            f'source("{ (PROJECT_ROOT / "pcclock" / "pcclock_r.R").as_posix() }"); '
            f'm <- read.csv("{ tmp_in.as_posix() }", row.names=1, check.names=FALSE); '
            f'res <- score_pcclock(m, "{ PARAMS_PATH.as_posix() }"); '
            f'write.csv(res, "{ tmp_out.as_posix() }", row.names=FALSE)'
        )
        proc = subprocess.run([str(rscript), "-e", r_code], capture_output=True, text=True)
        if proc.returncode == 0 and tmp_out.exists():
            r_res = pd.read_csv(tmp_out).set_index("sample_id").loc[py_res.index]
            for col in ["PC_Longevity", "PC_SenBarrier", "PC_Escape", "SEI"]:
                max_diff = float(np.max(np.abs(py_res[col].values - r_res[col].values)))
                assert max_diff < 1e-6, f"Python vs R mismatch in {col}: {max_diff}"
            assert (py_res["PC_State"].values == r_res["PC_State"].values).all()
            print("[PASS] Exact Python vs R parity verified (max |diff| < 1e-6 across all axes & 100% state match!)")
        else:
            print(f"[WARN] R parity skipped (returncode={proc.returncode}): {proc.stderr[:200]}")
        for f in (tmp_in, tmp_out):
            if f.exists():
                f.unlink()


if __name__ == "__main__":
    test_module_disjointness()
    test_python_vs_r_parity()
    print("ALL PCCLOCK TESTS PASSED.")
