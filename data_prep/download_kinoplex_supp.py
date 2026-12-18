#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载 KinoPlex 论文补充材料 MOESM5（结构可磷酸化模型输出，Supplementary Table 2）。

输出：origin_data/kinoplex/Complete_KinoPlex_2026_3239_MOESM5.xlsx
用法（WSL 项目根目录）：python3 data_prep/download_kinoplex_supp.py [--proxy http://...]
断点续传，完成后校验大小与 MD5。
"""

import argparse
import hashlib
import os
import time
import urllib.request

URL = ('https://media.springernature.com/original/springer-static/esm/'
       'art%3A10.1038%2Fs41587-026-03239-5/MediaObjects/'
       '41587_2026_3239_MOESM5_ESM.xlsx')
SIZE = 17223084
MD5 = 'b639393d166b9541556c81a645614a7a'
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       'origin_data', 'kinoplex')
OUT_PATH = os.path.join(OUT_DIR, 'Complete_KinoPlex_2026_3239_MOESM5.xlsx')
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
                if done and resp.status == 200:
                    done = 0
                log(f'总大小 {SIZE}，从 {done} 字节处继续')
                mode = 'ab' if done else 'wb'
                with open(tmp, mode) as f:
                    while True:
                        chunk = resp.read(CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
            break
        except Exception as e:
            log(f'中断：{e}，10 秒后重试')
            time.sleep(10)
    os.replace(tmp, OUT_PATH)
    got_size = os.path.getsize(OUT_PATH)
    got_md5 = md5_of(OUT_PATH)
    if got_size == SIZE and got_md5 == MD5:
        log(f'完成：{got_size} 字节，MD5 {got_md5}')
    else:
        raise SystemExit(f'校验不符：大小 {got_size}（期望 {SIZE}），MD5 {got_md5}（期望 {MD5}）')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--proxy', default=None, help='http 代理，如 http://127.0.0.1:7890')
    args = ap.parse_args()
    download()
