"""Host-aware non-synced storage root resolution per multi-PC dataset-storage policy.

- EVA00-ROG -> D:\\omics_data_repos and D:\\AG_data_pool
- EVA09 / EVAX -> C:\\omics_data_repos and C:\\AG_data_pool
- Environment variables OMICS_DATA_REPOS / AG_DATA_POOL always take precedence.
"""
from __future__ import annotations
import os
from pathlib import Path


def get_omics_root() -> Path:
    for var in ("OMICS_DATA_REPOS", "OMICS_DATA_ROOT"):
        val = os.environ.get(var)
        if val and Path(val).exists():
            return Path(val)
    host = os.environ.get("COMPUTERNAME", "").upper()
    if host == "EVA00-ROG" or Path(r"D:\omics_data_repos").exists():
        return Path(r"D:\omics_data_repos")
    return Path(r"C:\omics_data_repos")


def get_pool_root(project_subdir: str = "2026-45_mm_molecular_clock") -> Path:
    val = os.environ.get("AG_DATA_POOL")
    if val:
        base = Path(val)
    else:
        host = os.environ.get("COMPUTERNAME", "").upper()
        base = Path(r"D:\AG_data_pool") if (host == "EVA00-ROG" or Path(r"D:\AG_data_pool").exists()) else Path(r"C:\AG_data_pool")
    out = base / project_subdir
    out.mkdir(parents=True, exist_ok=True)
    return out
