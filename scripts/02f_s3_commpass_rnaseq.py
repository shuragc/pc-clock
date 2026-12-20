#!/usr/bin/env python3
"""Ultra-fast parallel downloader for MMRF-COMMPASS baseline STAR RNA-seq counts directly from
the NCI GDC AWS Open Data S3 bucket (gdc-mmrf-commpass-phs000748-2-open.s3.amazonaws.com).
"""
import os
import socket
import sys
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
RNA_DIR = DEST / "测序数据" / "rnaseq"
RNA_DIR.mkdir(parents=True, exist_ok=True)
S3_BASE = "https://gdc-mmrf-commpass-phs000748-2-open.s3.amazonaws.com"


def pick_baseline(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["is_primary"] = d["sample_submitter_id"].astype(str).str.contains("_1_BM", na=False) | d["sample_type"].astype(str).str.contains("Primary", case=False, na=False)
    return d.sort_values(["is_primary", "file_size"], ascending=[False, False]).drop_duplicates("case_submitter_id", keep="first")


def fetch_one(row: tuple[str, str], retries: int = 4) -> tuple[bool, float]:
    fid, fname = row
    out_p = RNA_DIR / f"{fid}.tsv"
    if out_p.exists() and out_p.stat().st_size > 100_000:
        return True, 0.0
    url = f"{S3_BASE}/{fid}/{fname}"
    sess = requests.Session()
    for i in range(retries):
        try:
            r = sess.get(url, timeout=(15, 60))
            r.raise_for_status()
            if len(r.content) < 50_000:
                raise RuntimeError(f"Short content: {len(r.content)}")
            out_p.write_bytes(r.content)
            return True, len(r.content) / 1e6
        except Exception as e:
            if i == retries - 1:
                print(f"  [FAIL] {fid}: {e}", flush=True)
                return False, 0.0
            time.sleep(1.5 * (i + 1))
    return False, 0.0


def main():
    mf = pick_baseline(pd.read_csv(DEST / "非测序数据" / "gdc_manifest_rnaseq.tsv", sep="\t"))
    existing = {p.name.split(".", 1)[0] for p in RNA_DIR.iterdir() if p.is_file() and p.stat().st_size > 100_000}
    todo = [(r["file_id"], r["file_name"]) for _, r in mf.iterrows() if r["file_id"] not in existing]
    print(f"=== AWS S3 MMRF-COMMPASS RNA-seq: {len(todo)} remaining / {len(mf)} baseline cases (existing={len(existing)}) ===", flush=True)
    if not todo:
        return
    t0 = time.time()
    ok_cnt, fail_cnt, tot_mb = 0, 0, 0.0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(fetch_one, item) for item in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            ok, mb = fut.result()
            if ok:
                ok_cnt += 1
                tot_mb += mb
            else:
                fail_cnt += 1
            if k % 50 == 0 or k == len(todo):
                print(f"  [S3 RNA-seq] {k}/{len(todo)} done (ok={ok_cnt}, fail={fail_cnt}, {tot_mb:.0f} MB in {time.time()-t0:.1f}s)", flush=True)
    print(f"DONE S3 RNA-seq: total files on disk = {len(list(RNA_DIR.glob('*.tsv')))}", flush=True)


if __name__ == "__main__":
    main()
