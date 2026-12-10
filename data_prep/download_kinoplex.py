#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载 KinoPlex STY 结构 atlas（Vanderwall et al., Nat Biotechnol 2026，Zenodo 10.5281/zenodo.20633591）。

输出：origin_data/kinoplex/Complete_KinoPlex_STY_Structural_Atlas.feather
用法（WSL 项目根目录）：python3 data_prep/download_kinoplex.py [--proxy http://...]
支持断点续传，完成后校验 MD5。
"""

import argparse
import hashlib
import os
import time
import urllib.request

URL = ('https://zenodo.org/records/20633591/files/'
       'Complete_KinoPlex_STY_Structural_Atlas.feather?download=1')
MD5 = 'e8962791fd728c571174e4abec8fb69a'
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       'origin_data', 'kinoplex')
OUT_PATH = os.path.join(OUT_DIR, 'Complete_KinoPlex_STY_Structural_Atlas.feather')
CHUNK = 1024 * 1024


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def md5_of(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(CHUNK), b''):
            h.update(chunk)
    return h.hexdigest()


def download():
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = OUT_PATH + '.part'
    done = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    total = None
    while True:
        req = urllib.request.Request(URL)
        opener = urllib.request.build_opener()
        if done:
            req.add_header('Range', f'bytes={done}-')
        if args.proxy:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({'http': args.proxy, 'https': args.proxy}))
        try:
            with opener.open(req, timeout=120) as resp:
                if total is None:
                    total = int(resp.headers.get('Content-Range', '0/0').split('/')[-1]) or \
                        int(resp.headers.get('Content-Length', 0) or 0)
                    if done and resp.status == 200:
                        done = 0
                    log(f'总大小 {total / 1e9:.2f} GB，从 {done / 1e9:.2f} GB 处继续')
                mode = 'ab' if done else 'wb'
                with open(tmp, mode) as f:
                    while True:
                        chunk = resp.read(CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if done % (500 * CHUNK) < CHUNK:
                            log(f'已下载 {done / 1e9:.2f} GB'
                                + (f' / {total / 1e9:.2f} GB' if total else ''))
            break
        except Exception as e:
            log(f'中断：{e}，10 秒后从 {done / 1e9:.2f} GB 处重试')
            time.sleep(10)
    os.replace(tmp, OUT_PATH)
    log('下载完成，校验 MD5...')
    got = md5_of(OUT_PATH)
    if got == MD5:
        log('MD5 一致')
    else:
        os.remove(OUT_PATH)
        raise SystemExit(f'MD5 不符：{got}（期望 {MD5}），已删除，请重跑')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--proxy', default=None, help='http 代理，如 http://127.0.0.1:7890')
    args = ap.parse_args()
    download()
