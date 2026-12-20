#!/usr/bin/env python3
"""Fast gzip-compressed GDC /data batch downloader for remaining MMRF-COMMPASS baseline RNA-seq TSVs.

Uses GDC /data POST (returns ~6x gzip-compressed tar.gz) with batch_size=15 and 2 gentle workers
to maximize proxy throughput without connection drops. Automatically skips already-downloaded files.
"""
import io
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
RNA_DIR = DEST / "测序数据" / "rnaseq"
RNA_DIR.mkdir(parents=True, exist_ok=True)


def pick_baseline(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["is_primary"] = d["sample_submitter_id"].astype(str).str.contains("_1_BM", na=False) | d["sample_type"].astype(str).str.contains("Primary", case=False, na=False)
    return d.sort_values(["is_primary", "file_size"], ascending=[False, False]).drop_duplicates("case_submitter_id", keep="first")


def fetch_chunk(idx: int, chunk_ids: list[str], retries: int = 5) -> tuple[int, int, float, float]:
    id_set = set(chunk_ids)
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0"})
    for attempt in range(retries):
        t0 = time.time()
        try:
            r = sess.post("https://api.gdc.cancer.gov/data", json={"ids": chunk_ids}, timeout=(20, 120))
            r.raise_for_status()
            raw = r.content
            saved = 0
            if len(chunk_ids) == 1:
                (RNA_DIR / f"{chunk_ids[0]}.tsv").write_bytes(raw)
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
                            (RNA_DIR / f"{fid}.tsv").write_bytes(fobj.read())
                            saved += 1
            return idx, saved, len(raw) / 1e6, time.time() - t0
        except Exception as e:
            if attempt == retries - 1:
                print(f"  [FAIL chunk {idx}] {e}", flush=True)
                return idx, 0, 0.0, time.time() - t0
            time.sleep(2 * (attempt + 1))
    return idx, 0, 0.0, 0.0


def main():
    mf_rna = pick_baseline(pd.read_csv(DEST / "非测序数据" / "gdc_manifest_rnaseq.tsv", sep="\t"))
    mf_maf = pd.read_csv(DEST / "非测序数据" / "gdc_manifest_wxs_maf.tsv", sep="\t")
    mf_cnv = pd.read_csv(DEST / "非测序数据" / "gdc_manifest_wgs_cnv.tsv", sep="\t")
    paired_cases = set(mf_maf["case_submitter_id"]) & set(mf_cnv["case_submitter_id"])
    mf_rna["has_paired"] = mf_rna["case_submitter_id"].isin(paired_cases)
    mf_rna = mf_rna.sort_values("has_paired", ascending=False)

    existing = {p.name.split(".", 1)[0] for p in RNA_DIR.iterdir() if p.is_file() and p.stat().st_size > 100_000}
    todo = mf_rna[~mf_rna["file_id"].isin(existing)]["file_id"].tolist()
    print(f"=== GDC Compressed RNA-seq: {len(todo)} remaining / {len(mf_rna)} baseline (existing={len(existing)}, paired={int(mf_rna['has_paired'].sum())}) ===", flush=True)
    if not todo:
        return

    chunks = [todo[i : i + 15] for i in range(0, len(todo), 15)]
    t_all = time.time()
    total_saved = 0
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(fetch_chunk, i + 1, ch) for i, ch in enumerate(chunks)]
        for done_k, fut in enumerate(as_completed(futs), 1):
            cidx, n_s, mb, dt = fut.result()
            total_saved += n_s
            print(f"  [GDC RNA] {done_k:2d}/{len(chunks)} (chunk#{cidx:2d}) +{n_s:2d} files ({mb:5.1f} MB in {dt:4.1f}s) | total +{total_saved}/{len(todo)} ({time.time()-t_all:.0f}s)", flush=True)

    # Second pass for any single failed chunk
    existing2 = {p.name.split(".", 1)[0] for p in RNA_DIR.iterdir() if p.is_file() and p.stat().st_size > 100_000}
    rem2 = mf_rna[~mf_rna["file_id"].isin(existing2)]["file_id"].tolist()
    if rem2:
        print(f"=== Retry pass for {len(rem2)} missed files (batch_size=8) ===", flush=True)
        for j, st in enumerate(range(0, len(rem2), 8), 1):
            cidx, n_s, mb, dt = fetch_chunk(j, rem2[st : st + 8])
            print(f"  [RETRY] {j}: +{n_s} files ({mb:.1f} MB in {dt:.1f}s)", flush=True)

    final_n = len([p for p in RNA_DIR.iterdir() if p.is_file() and p.stat().st_size > 100_000])
    print(f"DONE GDC RNA-seq: {final_n} / {len(mf_rna)} baseline RNA-seq files ready!", flush=True)


if __name__ == "__main__":
    main()
