#!/usr/bin/env python3
"""Fast IPv4-forced GEO downloader for Branch 2 cohorts into C:\\omics_data_repos\\<GSE>."""
import gzip
import os
import re
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

# Force IPv4 to avoid Windows IPv6 stall on NCBI FTP/HTTPS
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
socket.getaddrinfo = _ipv4_getaddrinfo

OMICS_ROOT = Path(os.environ.get("OMICS_DATA_ROOT", r"C:\omics_data_repos"))
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})

def download_file(url: str, dest: Path, retries: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  [SKIP] {dest.parent.parent.name}/{dest.name} ({dest.stat().st_size/1e6:.2f} MB)", flush=True)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".b2part")
    for i in range(retries):
        try:
            t0 = time.time()
            with SESSION.get(url, stream=True, timeout=(15, 90)) as r:
                r.raise_for_status()
                total = 0
                with open(tmp, "wb") as out:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            out.write(chunk)
                            total += len(chunk)
            if total < 100:
                raise RuntimeError(f"Empty download ({total} bytes)")
            tmp.replace(dest)
            print(f"  [OK]   {dest.parent.parent.name}/{dest.name} ({total/1e6:.2f} MB in {time.time()-t0:.1f}s)", flush=True)
            return dest
        except Exception as e:
            print(f"  [RETRY {i+1}/{retries}] {dest.name}: {e}", flush=True)
            time.sleep(2 * (i + 1))
    print(f"  [FAIL] {url}", flush=True)
    return dest

def geo_prefix(gse: str) -> str:
    return gse[:-3] + "nnn"

def fetch_geo_matrices(gse: str, subdir: str = "测序数据"):
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{geo_prefix(gse)}/{gse}/matrix/"
    try:
        r = SESSION.get(url, timeout=(15, 30))
        r.raise_for_status()
        files = sorted(set(re.findall(r'href="([^"]+_series_matrix\.txt\.gz)"', r.text)))
        for f in files:
            download_file(url + f, OMICS_ROOT / gse / subdir / f)
    except Exception as e:
        print(f"  [WARN] {gse} matrix list failed: {e}", flush=True)

# Clean any 0-byte .part left by previous urllib run
for gse in ["GSE5900", "GSE6477", "GSE47552", "GSE24080", "GSE136337", "GSE9782", "GSE193531", "GSE230705"]:
    p = OMICS_ROOT / gse
    if p.exists():
        for part in p.rglob("*.part"):
            if part.stat().st_size == 0:
                try:
                    part.unlink()
                except Exception:
                    pass

print("=== 1. Downloading Precursor & MM Bulk Series Matrices ===", flush=True)
bulk_gses = ["GSE5900", "GSE6477", "GSE47552", "GSE24080", "GSE136337", "GSE9782"]
with ThreadPoolExecutor(max_workers=3) as ex:
    list(ex.map(fetch_geo_matrices, bulk_gses))

print("\n=== 2. Downloading GSE193531 (Boiarsky HD/MGUS/SMM/NDMM scRNA) ===", flush=True)
fetch_geo_matrices("GSE193531", subdir="非测序数据")
download_file(
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193531/suppl/GSE193531_umi-count-matrix.csv.gz",
    OMICS_ROOT / "GSE193531" / "测序数据" / "GSE193531_umi-count-matrix.csv.gz",
)

print("\n=== 3. Downloading GSE230705 (Duan Cell Reports 2023 normal BM LLPC scRNA+scBCR) ===", flush=True)
fetch_geo_matrices("GSE230705", subdir="非测序数据")
soft230 = download_file(
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE230nnn/GSE230705/soft/GSE230705_family.soft.gz",
    OMICS_ROOT / "GSE230705" / "非测序数据" / "GSE230705_family.soft.gz",
)
if soft230.exists() and soft230.stat().st_size > 1000:
    suppl_urls = []
    with gzip.open(soft230, "rt", encoding="utf-8", errors="replace") as fh:
        cur_gsm, cur_title = "", ""
        for line in fh:
            if line.startswith("^SAMPLE = "):
                cur_gsm = line.split("=", 1)[1].strip()
            elif line.startswith("!Sample_title = "):
                cur_title = line.split("=", 1)[1].strip()
            elif line.startswith("!Sample_supplementary_file_"):
                u = line.split("=", 1)[1].strip()
                if u and u.upper() != "NONE":
                    suppl_urls.append((cur_gsm, cur_title, u.replace("ftp://", "https://")))
    print(f"  GSE230705 GSM supplementary files: {len(suppl_urls)}", flush=True)
    for gsm, tit, u in suppl_urls[:20]:
        print(f"    {gsm} | {tit[:45]} | {u.split('/')[-1]}", flush=True)
    dl_list = [
        (u, OMICS_ROOT / "GSE230705" / "测序数据" / u.split("/")[-1])
        for _, _, u in suppl_urls
        if any(u.endswith(ext) for ext in [".h5", ".mtx.gz", ".tsv.gz", ".csv.gz", ".txt.gz"])
    ]
    print(f"  Downloading {len(dl_list)} processed files for GSE230705...", flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(lambda kv: download_file(kv[0], kv[1]), dl_list))

print("\n=== 4. Checking MM Methylation Candidates (GSE21304, GSE77540, GSE237299) ===", flush=True)
# Check GSE237299 sample descriptions (44 KB)
p237 = download_file(
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE237nnn/GSE237299/suppl/GSE237299_all_sample_descriptions_unedited.txt.gz",
    OMICS_ROOT / "GSE237299" / "非测序数据" / "GSE237299_all_sample_descriptions_unedited.txt.gz",
)
if p237.exists() and p237.stat().st_size > 1000:
    with gzip.open(p237, "rt", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
    print(f"  GSE237299 total rows: {len(lines)-1} | header: {lines[0].strip()[:100]}", flush=True)
    mm_hits = [l.strip() for l in lines[1:] if any(k in l.lower() for k in ["myeloma", "plasma", "mgus", "pcm"])]
    print(f"  GSE237299 MM/plasma hits: {len(mm_hits)}", flush=True)
    for h in mm_hits[:8]:
        print("   ", h[:130], flush=True)

# Also fetch GSE21304 (Walker Blood 2011: NPC + MGUS + MM + PCL methylation!) & GSE77540 (paired CNA + methylation + expr in MM!)
for mgse in ["GSE21304", "GSE77539", "GSE77540"]:
    fetch_geo_matrices(mgse)

print("\nDONE 02b_download_geo_cohorts.py", flush=True)
