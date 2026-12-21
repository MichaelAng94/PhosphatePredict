#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文献挖掘：基于 NCBI E-utilities 为激酶-底物预测对检索 PubMed 证据。

输入: prediction/kinase_substrate_predictions.csv（列 kinase, site, probability）
输出: prediction/litmining_results.csv + prediction/pubtator_cache.json（缓存，断点续跑）
用法（WSL 项目根目录）: python3 prediction/pubtator_litminer.py [--min-prob 0.5] [--workers 8]
默认仅处理 probability >= 0.5 的预测对；区间参数在过滤后的结果上计数。
"""
import csv
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(os.path.dirname(BASE_DIR), 'logs')
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, f"pubtator_litminer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'), logging.StreamHandler()],
)

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DEFAULT_API_KEY = '56312516e02d7422a5b29fef1b94c594a008'
RATE_LIMIT = 0.4
CACHE_FILE = os.path.join(BASE_DIR, "pubtator_cache.json")
PREDICTIONS_FILE = os.path.join(BASE_DIR, "kinase_substrate_predictions.csv")
MAPPING_FILE = os.path.join(os.path.dirname(BASE_DIR), "origin_data", "mapping_epsd_to_gene.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "litmining_results.csv")
API_KEY = ''
WORKERS = 4
MIN_PROB = 0.5
MAX_REQ_PER_SEC = 9.0
_lock = threading.Lock()
_next_slot = 0.0
_conn_local = threading.local()


def _throttle():
    global _next_slot
    with _lock:
        now = time.monotonic()
        wait = max(0.0, _next_slot - now)
        _next_slot = max(now, _next_slot) + 1.0 / MAX_REQ_PER_SEC
    if wait:
        time.sleep(wait)


def load_pairs(start_idx=0, end_idx=None, min_prob=0.5):
    df = pd.read_csv(PREDICTIONS_FILE)
    df = df[df['probability'] >= min_prob]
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
    import http.client

    params = dict(params)
    if API_KEY:
        params['api_key'] = API_KEY
    params.setdefault('tool', 'PhosphatePredict')
    host = urllib.parse.urlsplit(url).netloc
    path = f"{urllib.parse.urlsplit(url).path}?{urllib.parse.urlencode(params)}"
    for attempt in range(max_retries):
        _throttle()
        try:
            conn = getattr(_conn_local, 'conn', None)
            if conn is None:
                conn = http.client.HTTPSConnection(host, timeout=timeout)
                _conn_local.conn = conn
            conn.request('GET', path, headers={'User-Agent': 'PhosphatePredict/1.0 (educational use)'})
            resp = conn.getresponse()
            body = resp.read().decode('utf-8', errors='replace')
            if resp.status in (429, 500, 502, 503, 504):
                raise IOError(f'HTTP {resp.status}')
            return body
        except Exception as e:
            try:
                _conn_local.conn.close()
            except Exception:
                pass
            _conn_local.conn = None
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


def _evidence_sentences(kinase, substrate_gene, pmids):
    sentences = []
    kin_pat = re.compile(re.escape(kinase), re.IGNORECASE)
    sub_pat = re.compile(re.escape(substrate_gene), re.IGNORECASE)
    for art in efetch_abstracts(pmids[:5]):
        for sent in re.split(r'[.!?]\s+', art['evidence']):
            if len(sent) > 30 and kin_pat.search(sent) and sub_pat.search(sent):
                sentences.append(sent.strip()[:300])
                if len(sentences) >= 3:
                    return sentences
    return sentences


def search_block(kinase, substrate_gene):
    query = (f"{kinase}[Title/Abstract] AND {substrate_gene}[Title/Abstract] "
             f"AND (phosphorylation[Title/Abstract] OR phosphorylates[Title/Abstract])")
    result = esearch(query)
    count = int(result['count'] or 0)
    best = {'pmid_count': 0, 'pmids': [], 'evidence_sentences': [], 'query_used': ''}
    if count > 0:
        best['pmid_count'] = count
        best['pmids'] = result['idlist'][:10]
        best['query_used'] = query
        best['evidence_sentences'] = _evidence_sentences(kinase, substrate_gene, best['pmids'])
    return best


def search_literature(kinase, substrate_gene, substrate_site, block=None):
    if block is None:
        block = search_block(kinase, substrate_gene)
    pos = extract_site_info(substrate_site)['position']
    if not pos or block['pmid_count'] == 0:
        return dict(block)
    query = (f"{kinase}[Title/Abstract] AND {substrate_gene}[Title/Abstract] "
             f"AND {pos}[Title/Abstract] AND (phosphorylation[Title/Abstract] "
             f"OR phosphorylates[Title/Abstract] OR kinase[Title/Abstract])")
    result = esearch(query)
    count = int(result['count'] or 0)
    if count == 0:
        return dict(block)
    best = {'pmid_count': count, 'pmids': result['idlist'][:10],
            'evidence_sentences': [], 'query_used': query}
    best['evidence_sentences'] = _evidence_sentences(kinase, substrate_gene, best['pmids'])
    return best


def main():
    global API_KEY, WORKERS, MIN_PROB, MAX_REQ_PER_SEC
    pos_args = []
    skip_next = False
    for a in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if a.startswith('--'):
            skip_next = True
        else:
            pos_args.append(a)
    start_idx = int(pos_args[0]) if pos_args else 0
    end_idx = int(pos_args[1]) if len(pos_args) > 1 else None
    for i, a in enumerate(sys.argv[1:], start=1):
        if a == '--api-key' and i + 1 < len(sys.argv):
            API_KEY = sys.argv[i + 1]
        elif a == '--workers' and i + 1 < len(sys.argv):
            WORKERS = max(1, int(sys.argv[i + 1]))
        elif a == '--min-prob' and i + 1 < len(sys.argv):
            MIN_PROB = float(sys.argv[i + 1])
    if not API_KEY:
        API_KEY = DEFAULT_API_KEY
    MAX_REQ_PER_SEC = 10.0 if API_KEY else 2.8
    logging.info("日志: %s", LOG_PATH)
    pairs = load_pairs(start_idx, end_idx, MIN_PROB)
    logging.info("预测对: %d（区间 [%s, %s)，分数 >= %.3f），线程 %d，限速 %.1f req/s，API key %s",
                 len(pairs), start_idx, end_idx, MIN_PROB, WORKERS, MAX_REQ_PER_SEC,
                 '已配置' if API_KEY else '无')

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

    tasks = []
    for idx, (kinase, site, prob) in enumerate(pairs):
        gene = epsd2gene.get(str(site).split('_')[0], '')
        key = f"{kinase}|{gene}|{site}"
        tasks.append((idx, kinase, site, gene, key))
    n_cache = 0
    n_done = 0
    t0 = time.time()

    def query_gene(task):
        return task[3] or str(task[2])

    def block_worker(block):
        kinase, gene = block
        return block, search_block(kinase, gene)

    def worker(task):
        _, kinase, site, gene, key = task
        gene = query_gene(task)
        block = cache[f"{kinase}|{gene}"]
        return key, search_literature(kinase, gene, site, block)

    pool = ThreadPoolExecutor(max_workers=WORKERS) if WORKERS > 1 else None
    try:
        for off in range(0, len(tasks), 500):
            batch = tasks[off:off + 500]
            todo = [t for t in batch if t[4] not in cache]
            n_cache += len(batch) - len(todo)
            blocks = sorted({(t[1], query_gene(t)) for t in todo})
            block_todo = [b for b in blocks if f"{b[0]}|{b[1]}" not in cache]
            if pool is not None:
                for block, result in pool.map(block_worker, block_todo):
                    cache[f"{block[0]}|{block[1]}"] = result
            else:
                for block in block_todo:
                    _, result = block_worker(block)
                    cache[f"{block[0]}|{block[1]}"] = result
                    time.sleep(RATE_LIMIT)
            if block_todo:
                save_cache(cache)

            site_todo = []
            for task in todo:
                block = cache[f"{task[1]}|{query_gene(task)}"]
                if block['pmid_count'] == 0:
                    cache[task[4]] = dict(block)
                    n_done += 1
                else:
                    site_todo.append(task)
            if pool is not None:
                for key, result in pool.map(worker, site_todo):
                    cache[key] = result
                    n_done += 1
                    if n_done % 20 == 0:
                        save_cache(cache)
            else:
                for task in site_todo:
                    key, result = worker(task)
                    cache[key] = result
                    n_done += 1
                    if n_done % 20 == 0:
                        save_cache(cache)
                    time.sleep(RATE_LIMIT)
            save_cache(cache)

            for idx, kinase, site, gene, key in batch:
                result = cache[key]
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
                if (idx + 1) % 100 == 0:
                    logging.info("进度 %d/%d，缓存命中 %d，耗时 %.0fs",
                                 idx + 1, len(pairs), n_cache, time.time() - t0)
            fout.flush()
    finally:
        if pool is not None:
            pool.shutdown()

    fout.close()
    save_cache(cache)
    logging.info("\n完成: %s（缓存命中 %d/%d，新检索 %d，耗时 %.0fs）",
                 OUTPUT_CSV, n_cache, len(pairs), n_done, time.time() - t0)


if __name__ == '__main__':
    main()
