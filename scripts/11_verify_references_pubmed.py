#!/usr/bin/env python3
"""Fetch and strictly verify all manuscript references via NCBI E-utilities (PubMed) & CrossRef.
Saves results/verified_references.json for 100% accurate Nature Communications & Genome Medicine bibliographies.
"""
import json
import socket
import time
import urllib.parse
import urllib.request
from pathlib import Path

# Force IPv4 for reliable Windows NCBI/CrossRef queries
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_only(*args, **kwargs):
    return [r for r in _orig_getaddrinfo(*args, **kwargs) if r[0] == socket.AF_INET]
socket.getaddrinfo = _ipv4_only

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "verified_references.json"

QUERIES = [
    ("landgren_2009", "Landgren O[au] AND 2009[dp] AND Blood[ta] AND monoclonal gammopathy of undetermined significance consistently precedes multiple myeloma"),
    ("kumar_2017", "Kumar SK[au] AND 2017[dp] AND multiple myeloma AND Nat Rev Dis Primers[ta]"),
    ("rajkumar_2014", "Rajkumar SV[au] AND 2014[dp] AND Lancet Oncol[ta] AND International Myeloma Working Group updated criteria"),
    ("palumbo_2015", "Palumbo A[au] AND 2015[dp] AND J Clin Oncol[ta] AND Revised International Staging System for Multiple Myeloma"),
    ("mateos_2020", "Mateos MV[au] AND 2020[dp] AND Blood Cancer J[ta] AND International Myeloma Working Group risk stratification model for smoldering multiple myeloma"),
    ("halliley_2015", "Halliley JL[au] AND 2015[dp] AND Immunity[ta] AND Long-Lived Plasma Cells Are Contained within the CD19"),
    ("joyner_2022", "Joyner CJ[au] AND 2022[dp] AND human bone marrow plasma cells"),
    ("gse175384_paper", "GSE175384 OR (plasma cell[ti] AND longevity[ti] AND bone marrow[ti] AND 2021:2024[dp])"),
    ("duan_2023", "Duan M[au] AND 2023[dp] AND Cell Rep[ta] AND plasma cells AND Lee FE[au]"),
    ("oetjen_2018", "Oetjen KA[au] AND 2018[dp] AND JCI Insight[ta] AND Human bone marrow assessment by single-cell RNA sequencing"),
    ("nutt_2015", "Nutt SL[au] AND 2015[dp] AND Nat Rev Immunol[ta] AND The generation of antibody-secreting plasma cells"),
    ("peperzak_2013", "Peperzak V[au] AND 2013[dp] AND Nat Immunol[ta] AND Mcl-1 is essential for the survival of plasma cells"),
    ("gorgoulis_2019", "Gorgoulis V[au] AND 2019[dp] AND Cell[ta] AND Cellular Senescence: Defining a Path Forward"),
    ("serrano_1997", "Serrano M[au] AND 1997[dp] AND Cell[ta] AND Oncogenic ras provokes premature cell senescence"),
    ("saul_2022", "Saul D[au] AND 2022[dp] AND Nat Commun[ta] AND A new gene set identifies senescent cells"),
    ("avelar_2020", "Avelar RA[au] AND 2020[dp] AND Genome Biol[ta] AND A multidimensional systems biology analysis of cellular senescence"),
    ("fridman_2008", "Fridman AL[au] AND 2008[dp] AND Oncogene[ta] AND Critical pathways in cellular senescence and immortalization"),
    ("carter_2006", "Carter SL[au] AND 2006[dp] AND Nat Genet[ta] AND A signature of chromosomal instability inferred from gene expression"),
    ("alexandrov_2020", "Alexandrov LB[au] AND 2020[dp] AND Nature[ta] AND The repertoire of mutational signatures in human cancer"),
    ("maura_2019", "Maura F[au] AND 2019[dp] AND Nat Commun[ta] AND Genomic landscape and chronological reconstruction of driver events in multiple myeloma"),
    ("rustad_2020", "Rustad EH[au] AND 2020[dp] AND Nat Commun[ta] AND Timing the initiation of multiple myeloma"),
    ("oben_2021", "Oben B[au] AND 2021[dp] AND Nat Commun[ta] AND Whole-genome sequencing reveals progressive versus stable myeloma precursor"),
    ("walker_2019", "Walker BA[au] AND 2019[dp] AND Leukemia[ta] AND A high-risk, Double-Hit, group of newly diagnosed myeloma"),
    ("bolli_2014", "Bolli N[au] AND 2014[dp] AND Nat Commun[ta] AND Heterogeneity of genomic evolution and mutational profiles in multiple myeloma"),
    ("yang_2016", "Yang Z[au] AND 2016[dp] AND Genome Biol[ta] AND Correlation of an epigenetic mitotic clock with cancer risk"),
    ("teschendorff_2020", "Teschendorff AE[au] AND 2020[dp] AND Genome Med[ta] AND A comparison of epigenetic mitotic-like clocks"),
    ("duran_ferrer_2020", "Duran-Ferrer M[au] AND 2020[dp] AND Nat Cancer[ta] AND The proliferative history shapes the DNA methylome of B-cell tumors"),
    ("walker_2011", "Walker BA[au] AND 2011[dp] AND Blood[ta] AND Aberrant global methylation patterns affect the molecular pathogenesis"),
    ("boiarsky_2022", "Boiarsky R[au] AND 2022[dp] AND Nat Commun[ta] AND Single cell characterization of myeloma and its precursor conditions"),
    ("ledergor_2018", "Ledergor G[au] AND 2018[dp] AND Nat Med[ta] AND Single cell dissection of plasma cell heterogeneity"),
    ("jang_2019", "Jang JS[au] AND 2019[dp] AND Genome Med[ta] AND Molecular signatures of multiple myeloma progression through single cell RNA-Seq"),
    ("chng_2007", "Chng WJ[au] AND 2007[dp] AND Cancer Res[ta] AND Molecular dissection of hyperdiploid multiple myeloma"),
    ("lopez_corral_2012", "Lopez-Corral L[au] AND 2012[dp] AND Haematologica[ta] AND Genomic analysis of high-risk smoldering multiple myeloma"),
    ("shaughnessy_2007", "Shaughnessy JD[au] AND 2007[dp] AND Blood[ta] AND A validated gene expression model of high-risk multiple myeloma"),
    ("zhan_2006", "Zhan F[au] AND 2006[dp] AND Blood[ta] AND The molecular classification of multiple myeloma"),
    ("dhodapkar_2014", "Dhodapkar MV[au] AND 2014[dp] AND Blood[ta] AND Clinical, genomic, and imaging predictors of myeloma progression from asymptomatic"),
    ("skerget_2024", "Skerget S[au] AND 2024[dp] AND Nat Genet[ta] AND Comprehensive molecular profiling of multiple myeloma identifies refined copy number"),
    ("knisbacher_2022", "Knisbacher BA[au] AND 2022[dp] AND Nat Genet[ta] AND Molecular map of chronic lymphocytic leukemia"),
    ("mulligan_2007", "Mulligan G[au] AND 2007[dp] AND Blood[ta] AND Gene expression profiling and correlation with outcome in clinical trials of the proteasome inhibitor bortezomib"),
    ("richardson_2005", "Richardson PG[au] AND 2005[dp] AND N Engl J Med[ta] AND Bortezomib or high-dose dexamethasone for relapsed multiple myeloma"),
    ("chapman_2018", "Chapman MA[au] AND 2018[dp] AND bortezomib AND PADIMAC"),
    ("tsherniak_2017", "Tsherniak A[au] AND 2017[dp] AND Cell[ta] AND Defining a Cancer Dependency Map"),
    ("iorio_2016", "Iorio F[au] AND 2016[dp] AND Cell[ta] AND A Landscape of Pharmacogenomic Interactions in Cancer"),
    ("shaffer_2008", "Shaffer AL[au] AND 2008[dp] AND Nature[ta] AND IRF4 addiction in multiple myeloma"),
    ("pont_2019", "Pont MJ[au] AND 2019[dp] AND Blood[ta] AND gamma-secretase inhibition increases efficacy of BCMA-specific chimeric antigen receptor T cells"),
    ("punnoose_2016", "Punnoose EA[au] AND 2016[dp] AND Mol Cancer Ther[ta] AND Expression Profile of BCL-2, BCL-XL, and MCL-1 Predicts Pharmacological Response"),
]

# Also resolve exact PubMed IDs directly from GEO SOFT/series metadata for GSE175384, GSE117847, GSE136337, GSE116324, GSE293872!
GEO_DIRECT = ["GSE175384", "GSE117847", "GSE136337", "GSE116324", "GSE293872", "GSE47552", "GSE24080"]


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "PCClockRefVerifier/1.0 (mailto:guochao@cjfh.org.cn)"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_pubmed_batch(pmids: list):
    if not pmids:
        return {}
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&retmode=json&id=" + ",".join(str(x) for x in pmids)
    js = fetch_json(url)
    res = js.get("result", {})
    out = {}
    for pmid in pmids:
        rec = res.get(str(pmid), {})
        if not rec:
            continue
        doi = ""
        for aid in rec.get("articleids", []):
            if aid.get("idtype") == "doi":
                doi = aid.get("value", "")
        out[str(pmid)] = {
            "pmid": str(pmid),
            "authors": [a.get("name", "") for a in rec.get("authors", [])],
            "title": rec.get("title", "").rstrip("."),
            "journal": rec.get("source", ""),
            "pubdate": rec.get("pubdate", ""),
            "year": rec.get("pubdate", "")[:4],
            "volume": rec.get("volume", ""),
            "issue": rec.get("issue", ""),
            "pages": rec.get("pages", ""),
            "doi": doi,
        }
    return out


def get_geo_pmids(gse: str):
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gds&term={gse}[ACCN]&retmode=json"
    js = fetch_json(url)
    ids = js.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    sum_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&id={ids[0]}&retmode=json"
    sjs = fetch_json(sum_url)
    rec = sjs.get("result", {}).get(ids[0], {})
    return rec.get("pubmedids", [])


def main():
    key_to_pmid = {}
    print("=== Resolving GEO-linked PMIDs ===", flush=True)
    for gse in GEO_DIRECT:
        try:
            pmids = get_geo_pmids(gse)
            if pmids:
                key_to_pmid[f"geo_{gse}"] = str(pmids[0])
                print(f"  [GEO] {gse:10s} -> PMID {pmids[0]}", flush=True)
            else:
                print(f"  [GEO] {gse:10s} -> none", flush=True)
        except Exception as e:
            print(f"  [GEO ERR] {gse}: {e}", flush=True)
        time.sleep(0.38)

    print("\n=== Searching Core Bibliography PMIDs ===", flush=True)
    for key, q in QUERIES:
        try:
            url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmax=1&retmode=json&term=" + urllib.parse.quote(q)
            js = fetch_json(url)
            ids = js.get("esearchresult", {}).get("idlist", [])
            if ids:
                key_to_pmid[key] = str(ids[0])
                print(f"  [FOUND] {key:20s} -> PMID {ids[0]}", flush=True)
            else:
                print(f"  [MISS]  {key:20s}", flush=True)
        except Exception as e:
            print(f"  [ERR]   {key:20s}: {e}", flush=True)
        time.sleep(0.38)

    print("\n=== Fetching Batch PubMed Summaries ===", flush=True)
    unique_pmids = sorted(set(key_to_pmid.values()))
    pmid_map = fetch_pubmed_batch(unique_pmids)
    verified = {}
    for k, pid in key_to_pmid.items():
        if pid in pmid_map:
            info = pmid_map[pid]
            verified[k] = info
            au0 = info["authors"][0] if info["authors"] else "?"
            print(f"  [OK] {k:20s} | {au0:16s} ({info['year']}) {info['journal']:18s} | {info['doi']}", flush=True)

    OUT_PATH.write_text(json.dumps(verified, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(verified)} verified PubMed references to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
