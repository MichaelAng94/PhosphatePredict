#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""下载 AlphaFold Kinome 人类预测矩阵与激酶元数据，支持断点续传和大小校验。

用法（WSL 项目根目录）：python3 data_prep/download_afk.py [--proxy http://...]
数据许可：CC BY-NC 4.0（非商用）。
"""

import argparse
import os
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'origin_data/afk'
BASE_URL = 'https://ftp.ebi.ac.uk/pub/databases/alphafold/annotations/AlphaFold_Kinome/human'
FILES = (
    ('afk_phosphosite_kinase_prediction_score.csv', 1587501608),
    ('afk_predicted_kinase_metadata.csv', 25017),
)
CHUNK = 4 * 1024 * 1024
REPORT_EVERY = 256 * 1024 * 1024


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download_one(name, expected, base_url, proxy, retries):
    out = OUT_DIR / name
    part = OUT_DIR / (name + '.part')
    if out.exists():
        size = out.stat().st_size
        if size == expected:
            log(f'{name} 已存在，大小校验通过，跳过')
            return
        raise RuntimeError(f'{out} 已存在但大小为 {size}，期望 {expected}；请先移走该文件')

    done = part.stat().st_size if part.exists() else 0
    if done > expected:
        raise RuntimeError(f'{part} 大小 {done} 超过期望值 {expected}；请先移走该文件')
    failures = 0
    next_report = done + REPORT_EVERY
    while done < expected:
        req = urllib.request.Request(f'{base_url.rstrip("/")}/{name}')
        if done:
            req.add_header('Range', f'bytes={done}-')
        handler = urllib.request.ProxyHandler({'http': proxy, 'https': proxy}) if proxy else None
        opener = urllib.request.build_opener(handler) if handler else urllib.request.build_opener()
        try:
            with opener.open(req, timeout=180) as resp:
                if done and resp.status != 206:
                    log('服务器未按 Range 续传，重新下载该文件')
                    done = 0
                if resp.status == 206:
                    content_range = resp.headers.get('Content-Range', '')
                    if not content_range.startswith(f'bytes {done}-'):
                        raise IOError(f'Content-Range 与续传位置不符: {content_range}')
                log(f'{name}: 从 {done / 1e9:.3f} GB 开始')
                with open(part, 'ab' if done else 'wb') as f:
                    while True:
                        chunk = resp.read(CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if done >= next_report:
                            log(f'{name}: 已下载 {done / 1e9:.3f} / {expected / 1e9:.3f} GB')
                            next_report += REPORT_EVERY
            if done != expected:
                raise IOError(f'连接结束时大小为 {done}，期望 {expected}')
        except Exception as exc:
            failures += 1
            if failures > retries:
                raise RuntimeError(f'{name} 连续失败 {failures} 次，保留 {part} 供下次续传') from exc
            log(f'{name} 中断：{exc}；10 秒后续传（第 {failures}/{retries} 次）')
            time.sleep(10)

    if part.stat().st_size != expected:
        raise RuntimeError(f'{name} 大小校验失败')
    os.replace(part, out)
    log(f'{name} 完成：{out}（{expected} B）')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--proxy', default=None, help='http 代理，如 http://127.0.0.1:7890')
    ap.add_argument('--base-url', default=BASE_URL, help='human 文件所在 FTP 目录')
    ap.add_argument('--retries', type=int, default=30, help='每个文件允许的中断重试次数')
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES:
        download_one(name, expected, args.base_url, args.proxy, args.retries)


if __name__ == '__main__':
    main()
