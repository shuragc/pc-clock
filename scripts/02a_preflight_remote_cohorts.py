#!/usr/bin/env python3
"""Pre-flight inspect remote GEO (GSE230705, GSE193531, methylation) and GDC MMRF-COMMPASS sizes."""
import json
import re
import urllib.parse
import urllib.request

def fetch_text(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")

# 1. Inspect GSE230705 filelist & series_matrix header
print("=== 1. GSE230705 ===")
try:
    txt = fetch_text("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE230nnn/GSE230705/suppl/filelist.txt")
    print(txt[:1500])
except Exception as e:
    print("  ERR:", e)

# 2. Inspect GSE193531 matrix directory & suppl
print("=== 2. GSE193531 matrix/ ===")
try:
    html = fetch_text("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193531/matrix/")
    print(re.findall(r'href="([^"]+\.gz)"', html))
except Exception as e:
    print("  ERR:", e)

# 3. Search GEO for MM + MGUS + Normal plasma cell methylation (GPL13534 / GPL21145 / GPL8490)
print("=== 3. MM METHYLATION GEO SEARCH ===")
q = '("multiple myeloma"[Title] OR "myeloma"[Title]) AND ("methylation"[Title] OR "epigenome"[Title] OR "methylome"[Title]) AND gse[Entry Type]'
url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gds&retmode=json&retmax=25&term={urllib.parse.quote(q)}"
ids = json.loads(fetch_text(url))["esearchresult"]["idlist"]
if ids:
    url2 = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&retmode=json&id={','.join(ids)}"
    res = json.loads(fetch_text(url2))["result"]
    for i in ids:
        it = res.get(i, {})
        print(f"  {it.get('accession')} (n={it.get('n_samples')}, GPL{it.get('gpl')}): {it.get('title','')[:90]}")

# Also inspect GSE237299 briefly
print("=== 3b. GSE237299 suppl ===")
try:
    html = fetch_text("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE237nnn/GSE237299/suppl/")
    print(re.findall(r'href="([^"]+)"[^>]*>[^<]+</a>\s+\S+\s+\S+\s+(\S+)', html)[:10])
except Exception as e:
    print("  ERR:", e)

# 4. Check GDC MMRF-COMMPASS exact total size per data_type
print("=== 4. GDC MMRF-COMMPASS EXACT SIZES ===")
for dt in ["Gene Expression Quantification", "Masked Somatic Mutation", "Copy Number Segment"]:
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": ["MMRF-COMMPASS"]}},
            {"op": "in", "content": {"field": "access", "value": ["open"]}},
            {"op": "in", "content": {"field": "data_type", "value": [dt]}},
        ],
    }
    params = urllib.parse.urlencode({
        "filters": json.dumps(filters),
        "fields": "file_id,file_name,file_size,data_format",
        "size": "2000",
    })
    data = json.loads(fetch_text(f"https://api.gdc.cancer.gov/files?{params}", timeout=30))
    hits = data["data"]["hits"]
    tot_mb = sum(h.get("file_size", 0) for h in hits) / (1024 * 1024)
    sample_names = [h["file_name"] for h in hits[:2]]
    print(f"  {dt:32s}: n={len(hits):4d}, total={tot_mb:8.1f} MB | e.g. {sample_names}")
