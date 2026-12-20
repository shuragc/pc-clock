#!/usr/bin/env python3
"""Sequentially (polite rate-limit) download bulk GEO series matrices into C:\\omics_data_repos\\<GSE>."""
import os
import re
import socket
import time
from pathlib import Path
import requests

_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
socket.getaddrinfo = _ipv4_getaddrinfo

OMICS_ROOT = Path(os.environ.get("OMICS_DATA_ROOT", r"C:\omics_data_repos"))
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})

def geo_prefix(gse: str) -> str:
    return gse[:-3] + "nnn"

def download_file(url: str, dest: Path, retries: int = 5) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 5000:
        print(f"  [SKIP] {dest.parent.parent.name}/{dest.name} ({dest.stat().st_size/1e6:.2f} MB)", flush=True)
        return True
    tmp = dest.with_suffix(dest.suffix + ".b2part")
    for i in range(retries):
        try:
            t0 = time.time()
            with SESSION.get(url, stream=True, timeout=(20, 120)) as r:
                r.raise_for_status()
                tot = 0
                with open(tmp, "wb") as out:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            out.write(chunk)
                            tot += len(chunk)
            if tot < 1000:
                raise RuntimeError(f"Too small ({tot} bytes)")
            tmp.replace(dest)
            print(f"  [OK]   {dest.parent.parent.name}/{dest.name} ({tot/1e6:.2f} MB in {time.time()-t0:.1f}s)", flush=True)
            return True
        except Exception as e:
            print(f"  [RETRY {i+1}/{retries}] {dest.name}: {e}", flush=True)
            time.sleep(3 * (i + 1))
    print(f"  [FAIL] {url}", flush=True)
    return False

# Direct matrix filenames for single-platform & multi-platform series (avoid directory-listing 503 where possible, with fallback!)
targets = [
    ("GSE5900", ["GSE5900_series_matrix.txt.gz"]),
    ("GSE6477", ["GSE6477_series_matrix.txt.gz"]),
    ("GSE47552", ["GSE47552_series_matrix.txt.gz"]),
    ("GSE24080", ["GSE24080_series_matrix.txt.gz"]),
    ("GSE136337", ["GSE136337_series_matrix.txt.gz"]),
    ("GSE9782", ["GSE9782-GPL96_series_matrix.txt.gz", "GSE9782-GPL97_series_matrix.txt.gz"]),
    ("GSE77540", ["GSE77540-GPL6244_series_matrix.txt.gz", "GSE77540-GPL17148_series_matrix.txt.gz"]),
    ("GSE77539", ["GSE77539_series_matrix.txt.gz"]),
]

for gse, fnames in targets:
    print(f"\n=== {gse} ===", flush=True)
    base = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{geo_prefix(gse)}/{gse}/matrix/"
    for fn in fnames:
        ok = download_file(base + fn, OMICS_ROOT / gse / "测序数据" / fn)
        time.sleep(1.5)
        if not ok and len(fnames) == 1:
            # Fallback: inspect directory listing
            try:
                r = SESSION.get(base, timeout=(15, 30))
                if r.status_code == 200:
                    for found in sorted(set(re.findall(r'href="([^"]+_series_matrix\.txt\.gz)"', r.text))):
                        download_file(base + found, OMICS_ROOT / gse / "测序数据" / found)
                        time.sleep(1.5)
            except Exception as e:
                print(f"  [WARN] fallback list {gse}: {e}", flush=True)

print("\nDONE 02d_finish_geo_bulk.py", flush=True)
