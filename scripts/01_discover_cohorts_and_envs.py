#!/usr/bin/env python3
"""Discover exact public GEO & GDC cohorts + file sizes for Branch 2 (PC-Clock)."""
import json
import urllib.parse
import urllib.request
from pathlib import Path

def gds_search(term, retmax=15):
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        f"?db=gds&retmode=json&retmax={retmax}&term={urllib.parse.quote(term)}"
    )
    with urllib.request.urlopen(url, timeout=20) as r:
        ids = json.loads(r.read())["esearchresult"]["idlist"]
    if not ids:
        return []
    url2 = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
        f"?db=gds&retmode=json&id={','.join(ids)}"
    )
    with urllib.request.urlopen(url2, timeout=20) as r:
        res = json.loads(r.read())["result"]
    out = []
    for i in ids:
        item = res.get(i, {})
        out.append({
            "acc": item.get("accession"),
            "n": item.get("n_samples"),
            "gpl": item.get("gpl"),
            "title": item.get("title", "")[:100],
            "ftplink": item.get("ftplink", ""),
        })
    return out

def list_geo_suppl(gse):
    prefix = gse[:-3] + "nnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/suppl/"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            html = r.read().decode("utf-8", errors="replace")
        import re
        rows = re.findall(r'href="([^"]+)"[^>]*>[^<]+</a>\s+\S+\s+\S+\s+(\S+)', html)
        return [(f, sz) for f, sz in rows if not f.startswith("/") and f != "../"]
    except Exception as e:
        return [("ERR", str(e))]

print("=== 1. MM DNA METHYLATION (450K GPL13534 / EPIC GPL21145) ===")
for row in gds_search('("multiple myeloma" OR "MGUS" OR "plasma cell") AND (GPL13534[ACCN] OR GPL21145[ACCN]) AND gse[Entry Type]', 15):
    print(f"  {row['acc']} (n={row['n']}, GPL{row['gpl']}): {row['title']}")

print("\n=== 2. NORMAL LLPC / BONE MARROW PLASMA CELL scRNA ===")
for row in gds_search('("long-lived plasma" OR "bone marrow plasma cell" OR "antibody-secreting") AND "single cell" AND Homo sapiens[Organism] AND gse[Entry Type]', 10):
    print(f"  {row['acc']} (n={row['n']}, GPL{row['gpl']}): {row['title']}")

print("\n=== 3. GEO SUPPL CHECK FOR KEY BRANCH-2 COHORTS ===")
for gse in ["GSE230705", "GSE193531", "GSE5900", "GSE6477", "GSE47552", "GSE24080", "GSE136337", "GSE9782", "GSE234261", "GSE246342"]:
    files = list_geo_suppl(gse)
    print(f"  {gse}: {files[:6]}")

print("\n=== 4. NCI GDC MMRF-COMMPASS OPEN FILES SUMMARY ===")
try:
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": ["MMRF-COMMPASS"]}},
            {"op": "in", "content": {"field": "access", "value": ["open"]}},
        ],
    }
    params = urllib.parse.urlencode({
        "filters": json.dumps(filters),
        "facets": "data_type,experimental_strategy,data_format",
        "size": "0",
    })
    with urllib.request.urlopen(f"https://api.gdc.cancer.gov/files?{params}", timeout=20) as r:
        data = json.loads(r.read())
    for k, v in data["data"]["aggregations"].items():
        print(f"  GDC facet [{k}]:")
        for b in v["buckets"]:
            print(f"    {b['key']}: {b['doc_count']}")
except Exception as e:
    print("  GDC API ERR:", e)
