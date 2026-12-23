#!/usr/bin/env python3
"""按 GSE ID 下载或读取 GEO 缓存，不执行年龄解析和相关分析。

用法：
  python aging_analysis/geo/download_geo_datasets.py --gse GSE8479 --gse GSE11882
  python aging_analysis/geo/download_geo_datasets.py --ids-file geo_ids.txt
"""

import argparse
import csv
from datetime import datetime
import logging
from pathlib import Path
import re
import sys

try:
    import GEOparse
except ImportError:
    GEOparse = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / 'aging_analysis/geo/data'
LOG_DIR = PROJECT_ROOT / 'aging_analysis/geo/logs'
MANIFEST_FILE = DATA_DIR / 'geo_download_manifest.csv'
MANIFEST_FIELDS = [
    'gse_id', 'status', 'cache_path', 'n_samples', 'n_platforms',
    'n_probes', 'message', 'checked_at',
]


def configure_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f'geo_download_{datetime.now():%Y%m%d_%H%M%S}.log'
    formatter = logging.Formatter(
        '%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    return log_file


def read_requested_ids(gse_args, ids_file):
    raw_ids = list(gse_args or [])
    if ids_file is not None:
        with ids_file.open('r', encoding='utf-8-sig') as handle:
            for line in handle:
                value = line.split('#', 1)[0].strip()
                if value:
                    raw_ids.append(value)

    requested = []
    seen = set()
    for raw_id in raw_ids:
        value = raw_id.strip()
        gse_id = value.upper()
        if not re.fullmatch(r'GSE\d+', gse_id):
            gse_id = None
        key = gse_id if gse_id is not None else value
        if key in seen:
            continue
        seen.add(key)
        requested.append((value, gse_id))
    return requested


def find_cache_files(gse_id):
    patterns = (f'{gse_id}_family.soft*', f'{gse_id}*series_matrix.txt*')
    files = set()
    for pattern in patterns:
        files.update(path for path in DATA_DIR.glob(pattern) if path.is_file())
        cache_dir = DATA_DIR / gse_id
        if cache_dir.is_dir():
            files.update(path for path in cache_dir.rglob(pattern) if path.is_file())
    return sorted(files)


def make_record(gse_id, status, cache_path='', n_samples='', n_platforms='',
                n_probes='', message=''):
    return {
        'gse_id': gse_id,
        'status': status,
        'cache_path': cache_path,
        'n_samples': n_samples,
        'n_platforms': n_platforms,
        'n_probes': n_probes,
        'message': message,
        'checked_at': datetime.now().astimezone().isoformat(timespec='seconds'),
    }


def load_manifest():
    if not MANIFEST_FILE.exists():
        return {}
    with MANIFEST_FILE.open('r', encoding='utf-8-sig', newline='') as handle:
        return {
            row['gse_id']: {field: row.get(field, '') for field in MANIFEST_FIELDS}
            for row in csv.DictReader(handle)
            if row.get('gse_id')
        }


def save_manifest(records):
    temp_file = MANIFEST_FILE.with_name(f'{MANIFEST_FILE.name}.tmp')
    with temp_file.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(records.values())
    temp_file.replace(MANIFEST_FILE)


def get_platform_ids(gse):
    platform_ids = set(gse.gpls)
    for metadata in [gse.metadata] + [gsm.metadata for gsm in gse.gsms.values()]:
        values = metadata.get('platform_id', [])
        if not isinstance(values, (list, tuple)):
            values = [values]
        platform_ids.update(str(value).strip() for value in values if str(value).strip())
    return platform_ids


def download_or_read(gse_id):
    cached_files = find_cache_files(gse_id)
    logging.info('%s: %s', gse_id, '读取本地缓存' if cached_files else '开始下载')
    try:
        if cached_files:
            gse = GEOparse.get_GEO(
                filepath=str(cached_files[0]), destdir=str(DATA_DIR), silent=True,
            )
        else:
            gse = GEOparse.get_GEO(gse_id, destdir=str(DATA_DIR), silent=True)
        n_samples = len(gse.gsms)
        if n_samples == 0:
            raise ValueError('GEO 对象不含样本')

        platform_ids = get_platform_ids(gse)
        n_probes = sum(len(gpl.table) for gpl in gse.gpls.values()) if gse.gpls else ''
        cache_files = find_cache_files(gse_id)
        if not cache_files:
            raise FileNotFoundError('GEO 对象可读取，但未找到本地缓存文件')

        status = 'cached' if cached_files else 'downloaded'
        message = '本地缓存读取成功' if cached_files else '下载并读取成功'
        if not gse.gpls:
            message += '；未加载 GPL 注释，探针数未统计'
        record = make_record(
            gse_id=gse_id,
            status=status,
            cache_path=';'.join(str(path) for path in cache_files),
            n_samples=n_samples,
            n_platforms=len(platform_ids),
            n_probes=n_probes,
            message=message,
        )
        logging.info(
            '%s: %s，样本数=%d，平台数=%d，探针数=%s',
            gse_id, status, n_samples, len(platform_ids), n_probes or '未统计',
        )
        logging.info('%s: 缓存位置=%s', gse_id, record['cache_path'])
        return record
    except Exception as exc:
        logging.exception('%s 下载或读取失败', gse_id)
        return make_record(
            gse_id=gse_id,
            status='failed',
            cache_path=';'.join(str(path) for path in find_cache_files(gse_id)),
            message=f'{type(exc).__name__}: {exc}',
        )


def main():
    parser = argparse.ArgumentParser(description='批量下载并缓存 GEO 数据集')
    parser.add_argument(
        '--gse', action='append', metavar='GSE_ID',
        help='GSE 编号，可重复传入；也可与 --ids-file 合用',
    )
    parser.add_argument('--ids-file', type=Path, help='文本清单，每行一个 GSE ID，支持 # 注释')
    args = parser.parse_args()
    if not args.gse and not args.ids_file:
        parser.error('请至少提供一个 --gse 或 --ids-file')

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log_file = configure_logging()
    logging.info('本地日志: %s', log_file)
    logging.info('项目根目录: %s', PROJECT_ROOT)
    logging.info('运行参数: gse=%s, ids_file=%s', args.gse, args.ids_file)
    logging.info(
        '依赖版本: Python=%s, GEOparse=%s',
        sys.version.split()[0],
        getattr(GEOparse, '__version__', '未知') if GEOparse is not None else '未安装',
    )

    try:
        requested = read_requested_ids(args.gse, args.ids_file)
    except (OSError, UnicodeError) as exc:
        logging.error('无法读取 ID 清单 %s: %s', args.ids_file, exc)
        return 2
    if not requested:
        logging.error('未从命令行或清单中读取到 GSE ID')
        return 2

    try:
        manifest = load_manifest()
    except (OSError, csv.Error, KeyError) as exc:
        logging.error('无法读取已有下载清单 %s: %s；为避免覆盖历史记录，本次退出', MANIFEST_FILE, exc)
        return 2

    if GEOparse is None and any(gse_id is not None for _, gse_id in requested):
        logging.error('缺少必需依赖 GEOparse；合法 ID 将记为 failed，不执行下载')

    counts = {status: 0 for status in ('downloaded', 'cached', 'invalid', 'failed')}
    for raw_id, gse_id in requested:
        if gse_id is None:
            logging.error('非法 GSE ID，已跳过: %s', raw_id)
            record = make_record(raw_id, 'invalid', message='编号不符合 GSE\\d+ 格式')
        elif GEOparse is None:
            record = make_record(gse_id, 'failed', message='缺少必需依赖 GEOparse')
        else:
            record = download_or_read(gse_id)
        manifest[record['gse_id']] = record
        counts[record['status']] += 1
        try:
            save_manifest(manifest)
        except OSError as exc:
            logging.error('写入下载清单失败 %s: %s', MANIFEST_FILE, exc)
            return 2

    logging.info(
        '下载完成汇总: downloaded=%d, cached=%d, invalid=%d, failed=%d',
        counts['downloaded'], counts['cached'], counts['invalid'], counts['failed'],
    )
    logging.info('下载清单: %s', MANIFEST_FILE)
    logging.info('日志文件: %s', log_file)
    return 1 if counts['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
