#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文献挖掘：基于 NCBI E-utilities 为激酶-底物预测对检索 PubMed 证据。

输入: prediction/kinase_substrate_predictions.csv（列 kinase, site, probability）
输出: prediction/litmining_results.csv + prediction/pubtator_cache.json（缓存，断点续跑）
用法（WSL 项目根目录）: python3 prediction/pubtator_litminer.py
"""
import csv
import json
import logging
import os
import re
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
RATE_LIMIT = 0.4
CACHE_FILE = os.path.join(BASE_DIR, "pubtator_cache.json")
PREDICTIONS_FILE = os.path.join(BASE_DIR, "kinase_substrate_predictions.csv")
MAPPING_FILE = os.path.join(os.path.dirname(BASE_DIR), "origin_data", "mapping_epsd_to_gene.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "litmining_results.csv")


def load_pairs(start_idx=0, end_idx=None):
    df = pd.read_csv(PREDICTIONS_FILE)
    if end_idx is not None:
        df = df.iloc[start_idx:end_idx]
    elif start_idx:
        df = df.iloc[start_idx:]
    return df[['kinase', 'site', 'probability']].values.tolist()


def load_epsd_to_gene():
    df = pd.read_csv(MAPPING_FILE, dtype=str)
    return dict(zip(df['epsd_id'].str.strip(), df['gene_symbol'].str.strip()))


def load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_cache(cache):
    tmp = CACHE_FILE + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)
    os.replace(tmp, CACHE_FILE)


def _http_get(url, params, timeout=30, max_retries=5, delay=1.5):
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{url}?{query}",
                                 headers={'User-Agent': 'Mozilla/5.0 (educational use)'})
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode('utf-8', errors='replace')
        except Exception as e:
            if attempt == max_retries - 1:
                logging.warning("HTTP %s 失败: %s", url.split('/')[-1], str(e)[:120])
                return ''
            time.sleep(delay * (attempt + 1))
    return ''


def esearch(query, retmax=20):
    txt = _http_get(f"{EUTILS_BASE}/esearch.fcgi", {
        'db': 'pubmed', 'term': query, 'retmax': retmax,
        'retmode': 'json', 'sort': 'relevance'})
    if not txt:
        return {'idlist': [], 'count': '0'}
    try:
        r = json.loads(txt).get('esearchresult', {})
        return {'idlist': r.get('idlist', []), 'count': r.get('count', '0')}
    except Exception:
        return {'idlist': [], 'count': '0'}


def efetch_abstracts(pmids):
    if not pmids:
        return []
    xml = _http_get(f"{EUTILS_BASE}/efetch.fcgi", {
        'db': 'pubmed', 'id': ','.join(pmids), 'retmode': 'xml', 'rettype': 'abstract'})
    articles = []
    for block in xml.split('<PubmedArticle>')[1:]:
        pmid_m = re.search(r'<PMID[^>]*>(.*?)</PMID>', block)
        title_m = re.search(r'<ArticleTitle>(.*?)</ArticleTitle>', block, re.DOTALL)
        abst_m = re.search(r'<AbstractText[^>]*>(.*?)</AbstractText>', block, re.DOTALL)
        if pmid_m:
            title = re.sub(r'<[^>]+>', '', title_m.group(1)).strip() if title_m else ''
            abstract = re.sub(r'<[^>]+>', '', abst_m.group(1)).strip() if abst_m else ''
            articles.append({'pmid': pmid_m.group(1).strip(), 'evidence': f"{title} {abstract}".strip()})
    return articles


def extract_site_info(substrate_site):
    m = re.search(r'_(?:[STY])(\d+)$', str(substrate_site))
    return {'position': m.group(1), 'site_str': ''} if m else {'position': '', 'site_str': ''}


def search_literature(kinase, substrate_gene, substrate_site):
    pos = extract_site_info(substrate_site)['position']
    queries = []
    if pos:
        queries.append(f"{kinase}[Title/Abstract] AND {substrate_gene}[Title/Abstract] "
                       f"AND {pos}[Title/Abstract] AND (phosphorylation[Title/Abstract] "
                       f"OR phosphorylates[Title/Abstract] OR kinase[Title/Abstract])")
    queries.append(f"{kinase}[Title/Abstract] AND {substrate_gene}[Title/Abstract] "
                   f"AND (phosphorylation[Title/Abstract] OR phosphorylates[Title/Abstract])")

    best = {'pmid_count': 0, 'pmids': [], 'evidence_sentences': [], 'query_used': ''}
    for query in queries:
        result = esearch(query)
        count = int(result['count'] or 0)
        if count > best['pmid_count']:
            best['pmid_count'] = count
            best['pmids'] = result['idlist'][:10]
            best['query_used'] = query
        if count > 0:
            break

    if best['pmids']:
        kin_pat = re.compile(re.escape(kinase), re.IGNORECASE)
        sub_pat = re.compile(re.escape(substrate_gene), re.IGNORECASE)
        for art in efetch_abstracts(best['pmids'][:5]):
            for sent in re.split(r'[.!?]\s+', art['evidence']):
                if len(sent) > 30 and kin_pat.search(sent) and sub_pat.search(sent):
                    best['evidence_sentences'].append(sent.strip()[:300])
                    if len(best['evidence_sentences']) >= 3:
                        break
            if len(best['evidence_sentences']) >= 3:
                break
    return best


def main():
    start_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    end_idx = int(sys.argv[2]) if len(sys.argv) > 2 else None
    pairs = load_pairs(start_idx, end_idx)
    logging.info("预测对: %d（区间 [%s, %s)）", len(pairs), start_idx, end_idx)

    epsd2gene = load_epsd_to_gene()
    cache = load_cache()
    n_cache = 0
    append = os.path.exists(OUTPUT_CSV) and start_idx > 0
    fout = open(OUTPUT_CSV, 'a' if append else 'w', newline='', encoding='utf-8')
    writer = csv.DictWriter(fout, fieldnames=[
        'kinase', 'substrate', 'substrate_gene', 'pubmed_count', 'pmids',
        'confidence', 'evidence', 'query'])
    if not append:
        writer.writeheader()

    for idx, (kinase, site, prob) in enumerate(pairs):
        gene = epsd2gene.get(str(site).split('_')[0], '')
        key = f"{kinase}|{gene}|{site}"
        if key in cache:
            n_cache += 1
            result = cache[key]
        else:
            result = search_literature(kinase, gene or str(site), site)
            cache[key] = result
            if (idx + 1) % 20 == 0:
                save_cache(cache)
            time.sleep(RATE_LIMIT)

        count = result.get('pmid_count', 0)
        writer.writerow({
            'kinase': kinase, 'substrate': site, 'substrate_gene': gene,
            'pubmed_count': count,
            'pmids': '|'.join(result.get('pmids', [])[:10]),
            'confidence': 'High' if count >= 5 else ('Medium' if count >= 1 else 'Low'),
            'evidence': ' || '.join(result.get('evidence_sentences', [])[:2]),
            'query': result.get('query_used', ''),
        })
        sys.stdout.write(f"\r[{start_idx + idx + 1}/{start_idx + len(pairs)}] {kinase} -> {site}")
        sys.stdout.flush()

    fout.close()
    save_cache(cache)
    logging.info("\n完成: %s（缓存命中 %d/%d）", OUTPUT_CSV, n_cache, len(pairs))


if __name__ == '__main__':
    main()
