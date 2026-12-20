#!/usr/bin/env python3
"""Fast, proxy-resilient GDC downloader for MMRF-COMMPASS PAIRED baseline primary BM cohort.

Prioritizes the ~750-859 unique baseline primary BM cases that have RNA-seq (and their paired WXS MAF + WGS CNV),
using small fast chunks (batch_size=30 for MAF/CNV, 12 for RNA-seq) and 3 parallel workers with resume.
"""
import io
import json
import os
import socket
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pcclock.paths import get_omics_root

_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
socket.getaddrinfo = _ipv4_getaddrinfo

DEST = get_omics_root() / "MMRF_CoMMpass"


def pick_baseline(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["is_primary"] = d["sample_submitter_id"].astype(str).str.contains("_1_BM", na=False) | d["sample_type"].astype(str).str.contains("Primary", case=False, na=False)
    return d.sort_values(["is_primary", "file_size"], ascending=[False, False]).drop_duplicates("case_submitter_id", keep="first")


def download_chunk(chunk_ids: list[str], out_dir: Path, ext: str, retries: int = 6) -> tuple[int, float]:
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0"})
    id_set = set(chunk_ids)
    for i in range(retries):
        try:
            t0 = time.time()
            r = sess.post("https://api.gdc.cancer.gov/data", json={"ids": chunk_ids}, timeout=(25, 180))
            r.raise_for_status()
            raw = r.content
            saved = 0
            if len(chunk_ids) == 1:
                (out_dir / f"{chunk_ids[0]}{ext}").write_bytes(raw)
                saved = 1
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
                            saved += 1
            return saved, len(raw) / 1e6
        except Exception as e:
            if i == retries - 1:
                print(f"  [FAIL chunk size={len(chunk_ids)}]: {e}", flush=True)
                return 0, 0.0
            time.sleep(2 * (i + 1))
    return 0, 0.0


def run_stage(df_mf: pd.DataFrame, out_dir: Path, ext: str, batch_size: int, tag: str, workers: int = 3):
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.name.split(".", 1)[0].split("__", 1)[0] for p in out_dir.iterdir() if p.is_file() and p.stat().st_size > 100}
    todo = df_mf[~df_mf["file_id"].isin(existing)]["file_id"].tolist()
    print(f"\n=== [{tag}] {len(todo)} remaining / {len(df_mf)} baseline cases (existing={len(existing)}) ===", flush=True)
    if not todo:
        return
    chunks = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    done_files = 0
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(download_chunk, ch, out_dir, ext) for ch in chunks]
        for k, fut in enumerate(as_completed(futs), 1):
            n_saved, mb = fut.result()
            done_files += n_saved
            if k % 3 == 0 or k == len(chunks):
                print(f"  [{tag}] chunk {k}/{len(chunks)} | +{done_files}/{len(todo)} files ({time.time()-t_start:.0f}s)", flush=True)


def main():
    mf_rna = pick_baseline(pd.read_csv(DEST / "非测序数据" / "gdc_manifest_rnaseq.tsv", sep="\t"))
    rna_cases = set(mf_rna["case_submitter_id"])
    mf_maf = pick_baseline(pd.read_csv(DEST / "非测序数据" / "gdc_manifest_wxs_maf.tsv", sep="\t"))
    mf_cnv = pick_baseline(pd.read_csv(DEST / "非测序数据" / "gdc_manifest_wgs_cnv.tsv", sep="\t"))

    # Prioritize cases that have RNA-seq (paired multi-omics!), ~760-780 unique NDMM cases
    mf_maf_p = mf_maf[mf_maf["case_submitter_id"].isin(rna_cases)]
    mf_cnv_p = mf_cnv[mf_cnv["case_submitter_id"].isin(rna_cases)]
    print(f"Baseline unique cases: RNA={len(mf_rna)}, Paired MAF={len(mf_maf_p)}, Paired WGS CNV={len(mf_cnv_p)}", flush=True)

    run_stage(mf_maf_p, DEST / "测序数据" / "wxs_maf", ".maf.gz", batch_size=35, tag="WXS_MAF", workers=3)
    run_stage(mf_cnv_p, DEST / "测序数据" / "wgs_cnv", ".seg.txt", batch_size=35, tag="WGS_CNV", workers=3)
    run_stage(mf_rna, DEST / "测序数据" / "rnaseq", ".tsv", batch_size=12, tag="RNA_SEQ", workers=4)
    print("\nDONE 02e_fast_commpass_download.py", flush=True)


if __name__ == "__main__":
    main()
