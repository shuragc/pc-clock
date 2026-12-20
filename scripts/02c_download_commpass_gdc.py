#!/usr/bin/env python3
"""Fast IPv4-forced GDC downloader for MMRF-COMMPASS clinical, WXS MAF, WGS CNV, and STAR RNA-seq."""
import io
import json
import os
import socket
import tarfile
import time
from pathlib import Path
import pandas as pd
import requests

# Force IPv4 to avoid Windows IPv6 timeout
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
socket.getaddrinfo = _ipv4_getaddrinfo

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pcclock.paths import get_omics_root

OMICS_ROOT = get_omics_root()
print(f"Using OMICS_ROOT = {OMICS_ROOT}", flush=True)
DEST = OMICS_ROOT / "MMRF_CoMMpass"
(DEST / "非测序数据").mkdir(parents=True, exist_ok=True)
(DEST / "测序数据" / "rnaseq").mkdir(parents=True, exist_ok=True)
(DEST / "测序数据" / "wxs_maf").mkdir(parents=True, exist_ok=True)
(DEST / "测序数据" / "wgs_cnv").mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})

def gdc_post(url: str, payload: dict, timeout: int = 240, retries: int = 5) -> bytes:
    for i in range(retries):
        try:
            r = SESSION.post(url, json=payload, timeout=(20, timeout))
            r.raise_for_status()
            return r.content
        except Exception as e:
            print(f"  [RETRY {i+1}/{retries}] POST {url}: {e}", flush=True)
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"GDC POST failed: {url}")

# 1. Clinical cases
clin_json = DEST / "非测序数据" / "gdc_mmrf_commpass_cases.json"
if not clin_json.exists() or clin_json.stat().st_size < 10000:
    print("=== 1. Fetching GDC MMRF-COMMPASS clinical cases ===", flush=True)
    raw = gdc_post("https://api.gdc.cancer.gov/cases", {
        "filters": {"op": "in", "content": {"field": "project.project_id", "value": ["MMRF-COMMPASS"]}},
        "expand": "demographic,diagnoses,diagnoses.treatments,exposures,follow_ups,samples",
        "format": "JSON",
        "size": "2000",
    }, timeout=120)
    clin_json.write_bytes(raw)
    print(f"  Saved {clin_json.name} ({len(raw)/1e6:.2f} MB)", flush=True)
else:
    print(f"  [SKIP] {clin_json.name}", flush=True)

cases = json.loads(clin_json.read_text(encoding="utf-8"))["data"]["hits"]
rows = []
for c in cases:
    demo = c.get("demographic") or {}
    diags = c.get("diagnoses") or [{}]
    d0 = diags[0] if diags else {}
    fups = c.get("follow_ups") or []
    max_fu = None
    prog_days = None
    prog_event = 0
    for f in fups:
        dfu = f.get("days_to_follow_up")
        if dfu is not None:
            max_fu = dfu if max_fu is None else max(max_fu, dfu)
        if str(f.get("progression_or_recurrence", "")).lower() == "yes" or f.get("disease_response") in ["Progressive Disease", "PD"]:
            prog_event = 1
            dp = f.get("days_to_recurrence") or f.get("days_to_progression") or dfu
            if dp is not None:
                prog_days = dp if prog_days is None else min(prog_days, dp)
    treats = d0.get("treatments") or []
    agents = sorted(set(str(t.get("therapeutic_agents", "")) for t in treats if t.get("therapeutic_agents")))
    rows.append({
        "case_id": c.get("case_id"),
        "submitter_id": c.get("submitter_id"),
        "gender": demo.get("gender"),
        "race": demo.get("race"),
        "vital_status": demo.get("vital_status"),
        "days_to_death": demo.get("days_to_death"),
        "age_at_index": demo.get("age_at_index"),
        "age_at_diagnosis_days": d0.get("age_at_diagnosis"),
        "iss_stage": d0.get("iss_stage"),
        "primary_diagnosis": d0.get("primary_diagnosis"),
        "days_to_last_follow_up": d0.get("days_to_last_follow_up") if d0.get("days_to_last_follow_up") is not None else max_fu,
        "max_follow_up_days": max_fu,
        "prog_event_fup": prog_event,
        "prog_days_fup": prog_days,
        "therapeutic_agents": ";".join(agents[:12]),
    })
df_clin = pd.DataFrame(rows)
df_clin.to_csv(DEST / "非测序数据" / "mmrf_commpass_clinical_summary.tsv", sep="\t", index=False)
print(f"  Clinical summary: {df_clin.shape} | vital={df_clin['vital_status'].value_counts(dropna=False).to_dict()}", flush=True)

# 2. Manifests
def fetch_manifest(data_type: str, tag: str) -> pd.DataFrame:
    mf_path = DEST / "非测序数据" / f"gdc_manifest_{tag}.tsv"
    if mf_path.exists() and mf_path.stat().st_size > 1000:
        df = pd.read_csv(mf_path, sep="\t")
        print(f"  [SKIP manifest] {tag}: {len(df)} files", flush=True)
        return df
    res = json.loads(gdc_post("https://api.gdc.cancer.gov/files", {
        "filters": {
            "op": "and",
            "content": [
                {"op": "in", "content": {"field": "cases.project.project_id", "value": ["MMRF-COMMPASS"]}},
                {"op": "in", "content": {"field": "access", "value": ["open"]}},
                {"op": "in", "content": {"field": "data_type", "value": [data_type]}},
            ],
        },
        "fields": "file_id,file_name,file_size,data_format,experimental_strategy,cases.case_id,cases.submitter_id,cases.samples.sample_id,cases.samples.submitter_id,cases.samples.sample_type",
        "format": "JSON",
        "size": "2000",
    }, timeout=120))
    mrows = []
    for h in res["data"]["hits"]:
        case0 = (h.get("cases") or [{}])[0]
        samp0 = (case0.get("samples") or [{}])[0]
        mrows.append({
            "file_id": h["file_id"],
            "file_name": h["file_name"],
            "file_size": h.get("file_size", 0),
            "case_id": case0.get("case_id"),
            "case_submitter_id": case0.get("submitter_id"),
            "sample_submitter_id": samp0.get("submitter_id"),
            "sample_type": samp0.get("sample_type"),
        })
    df = pd.DataFrame(mrows)
    df.to_csv(mf_path, sep="\t", index=False)
    print(f"  Saved manifest {tag}: {len(df)} files ({df['file_size'].sum()/1e6:.1f} MB)", flush=True)
    return df

mf_maf = fetch_manifest("Masked Somatic Mutation", "wxs_maf")
mf_cnv = fetch_manifest("Copy Number Segment", "wgs_cnv")
mf_rna = fetch_manifest("Gene Expression Quantification", "rnaseq")

def download_gdc_batch(df_mf: pd.DataFrame, out_dir: Path, batch_size: int = 100, tag: str = "", ext: str = ".dat"):
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.name.split(".", 1)[0].split("__", 1)[0] for p in out_dir.iterdir() if p.is_file() and p.stat().st_size > 100}
    todo = df_mf[~df_mf["file_id"].isin(existing)].copy()
    print(f"\n=== Downloading {tag}: {len(todo)} remaining / {len(df_mf)} total ===", flush=True)
    if len(todo) == 0:
        return
    ids = todo["file_id"].tolist()
    id_set = set(ids)
    for start in range(0, len(ids), batch_size):
        chunk = ids[start:start + batch_size]
        t0 = time.time()
        raw = gdc_post("https://api.gdc.cancer.gov/data", {"ids": chunk}, timeout=300)
        out_dir.mkdir(parents=True, exist_ok=True)
        if len(chunk) == 1:
            fid = chunk[0]
            (out_dir / f"{fid}{ext}").write_bytes(raw)
        else:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
                for m in tf.getmembers():
                    if not m.isfile() or m.name.endswith("MANIFEST.txt"):
                        continue
                    parts = m.name.replace("\\", "/").split("/")
                    fid = next((p for p in parts if p in id_set), None)
                    if fid is None:
                        continue
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        (out_dir / f"{fid}{ext}").write_bytes(fobj.read())
        print(f"  [{tag}] {min(start+batch_size, len(ids))}/{len(ids)} ({len(raw)/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)

download_gdc_batch(mf_maf, DEST / "测序数据" / "wxs_maf", batch_size=200, tag="WXS_MAF", ext=".maf.gz")
download_gdc_batch(mf_cnv, DEST / "测序数据" / "wgs_cnv", batch_size=200, tag="WGS_CNV", ext=".seg.txt")
download_gdc_batch(mf_rna, DEST / "测序数据" / "rnaseq", batch_size=50, tag="RNA_SEQ", ext=".tsv")

print("\nDONE 02c_download_commpass_gdc.py", flush=True)
