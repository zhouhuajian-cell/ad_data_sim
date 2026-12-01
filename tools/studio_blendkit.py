"""Blendkit acquisition gateway. Credentials never enter API responses or task files."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

import requests

ROOT = Path(os.getenv('PSIM_BLENDKIT_ROOT', '/data/avsynth/blendkit'))
TOKEN_FILE = Path(os.getenv('PSIM_BLENDKIT_TOKEN_FILE', '/root/.config/perceptionsim/blendkit.token'))
API = 'https://www.blenderkit.com/api/v1'
HOSTS = {'www.blenderkit.com', 'www.blendkit.com', 'assets.blenderkit.com',
         'assets.blendkit.com', 'public.blenderkit.com', 'public.blendkit.com'}
_SEARCH_CACHE = {}


def _token():
    return os.getenv('BLENDKIT_API_KEY', '').strip() or (TOKEN_FILE.read_text().strip() if TOKEN_FILE.is_file() else '')


def _get(path, params=None):
    headers = {'User-Agent': 'PerceptionSim-AssetStudio/1.0'}
    token = _token()
    if token: headers['Authorization'] = 'Bearer ' + token
    try:
        r = requests.get(API + path, params=params, headers=headers, timeout=(10, 45))
    except requests.RequestException:
        raise RuntimeError('Blendkit 连接失败，请稍后重试') from None
    if r.status_code in (401, 403): raise ValueError('Blendkit 授权失败或当前账户无此素材权限')
    if r.status_code == 429: raise ValueError('Blendkit 请求过于频繁，请稍后重试')
    if not r.ok: raise RuntimeError('Blendkit 服务返回 HTTP ' + str(r.status_code))
    return r.json()


def _uid(value):
    try: return str(uuid.UUID(str(value)))
    except (ValueError, TypeError): raise ValueError('素材编号无效') from None


def _safe_url(value):
    from urllib.parse import urlparse
    p = urlparse(value or '')
    if p.scheme != 'https' or p.hostname not in HOSTS or p.username or p.password:
        raise ValueError('素材下载地址不在允许的来源中')
    return value


def asset(uid):
    uid = _uid(uid)
    rows = _get('/search/', {'query': 'asset_base_id:' + uid, 'page_size': 1})['results']
    if not rows or rows[0]['assetBaseId'] != uid: raise ValueError('素材不存在')
    return rows[0]


def _card(a):
    thumb = next((f.get('thumbnailMiddleUrl') or f.get('fileThumbnailLarge') for f in a.get('files', []) if f.get('fileType') == 'thumbnail'), '')
    try: thumb = _safe_url(thumb) if thumb else ''
    except ValueError: thumb = ''
    d = a.get('dictParameters') or {}
    category = a.get('category', '')
    suggested = {'standard': 'car', 'luxury': 'car', 'historical': 'car', 'racing': 'car',
                 'truck': 'truck', 'van': 'van', 'bus': 'bus', 'motorcycle': 'motorcycle',
                 'bicycle': 'bicycle'}.get(category, '') if a['assetType'] == 'model' else ''
    return {'id': a['assetBaseId'], 'name': a.get('displayName') or a['name'],
            'type': a['assetType'], 'free': bool(a.get('isFree')),
            'license': a.get('license'), 'author': (a.get('author') or {}).get('fullName', ''),
            'thumbnail': thumb, 'polygons': d.get('faceCount'), 'suggested_class': suggested,
            'dimensions': [d.get('dimensionX'), d.get('dimensionY'), d.get('dimensionZ')],
            'url': 'https://www.blendkit.com/asset-gallery-detail/' + a['assetBaseId'] + '/',
            'bytes': next((f.get('fileUploadSize') for f in a.get('files', []) if f.get('fileType') in ('blend', 'hdr')), 0)}


def search(query='', kind='model', page=1, free=False):
    if kind not in ('model', 'material', 'hdr'): raise ValueError('素材类型无效')
    page = max(1, min(int(page), 100))
    # Quoted user text cannot inject catalog query operators.
    words = re.sub(r'[^\w\s\-]', ' ', str(query))[:100].strip()
    q = words + ' asset_type:' + kind + (' is_free:true' if free else '')
    key = (q, page)
    cached = _SEARCH_CACHE.get(key)
    if cached and time.monotonic() - cached[0] < 60: return cached[1]
    result = _get('/search/', {'query': q, 'page': page, 'page_size': 18})
    payload = {'ok': True, 'items': [_card(a) for a in result.get('results', [])],
               'total': result.get('count', 0), 'has_next': bool(result.get('next')), 'page': page}
    if len(_SEARCH_CACHE) >= 64: _SEARCH_CACHE.pop(next(iter(_SEARCH_CACHE)), None)
    _SEARCH_CACHE[key] = (time.monotonic(), payload)
    return payload


def task_dir(task):
    if not re.fullmatch(r'[0-9a-f]{32}', str(task)): raise ValueError('任务编号无效')
    p = ROOT / 'tasks' / task
    if not p.is_dir(): raise ValueError('下载任务不存在')
    return p


def source_file(task):
    state = status(task)
    if state.get('state') != 'completed': raise ValueError('素材尚未下载完成')
    name = state.get('source_filename') or ('source.hdr' if state.get('kind') == 'hdr' else 'source.blend')
    if name not in ('source.blend', 'source.hdr', 'source.exr'): raise ValueError('源文件格式无效')
    return task_dir(task) / name


def write_status(folder, **data):
    data['updated_at'] = time.time()
    tmp = folder / ('status.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, folder / 'status.json')


def status(task):
    p = task_dir(task)
    data = json.loads((p / 'status.json').read_text(encoding='utf-8'))
    # Recover interrupted workers instead of displaying a permanent running state.
    if data.get('state') in ('running', 'queued') and data.get('pid'):
        try: os.kill(int(data['pid']), 0)
        except ProcessLookupError:
            write_status(p, **dict(data, state='failed', error='下载进程中断，请重新下载'))
            data = json.loads((p / 'status.json').read_text(encoding='utf-8'))
    return dict(data, ok=True, task=task)


def tasks():
    items = []
    base = ROOT / 'tasks'
    for p in base.iterdir() if base.is_dir() else []:
        if not p.is_dir() or not re.fullmatch(r'[0-9a-f]{32}', p.name): continue
        try: items.append(status(p.name))
        except (OSError, ValueError): continue
    items.sort(key=lambda x: x.get('created_at', 0), reverse=True)
    return {'ok': True, 'configured': bool(_token()), 'items': items[:100],
            'active': sum(x.get('state') in ('queued', 'running') for x in items)}


def submit(body):
    uid = _uid(body.get('asset_id'))
    # Reuse active/completed acquisitions of the same asset instead of duplicating GBs.
    for t in tasks()['items']:
        if t.get('asset_id') == uid and t.get('state') in ('queued', 'running', 'completed'):
            return {'ok': True, 'task': t['task'], 'reused': True}
    task = uuid.uuid4().hex
    folder = ROOT / 'tasks' / task
    folder.mkdir(parents=True, mode=0o700)
    data = {'state': 'queued', 'asset_id': uid, 'created_at': time.time(), 'progress': 0}
    write_status(folder, **data)
    with (folder / 'worker.log').open('ab') as log:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name('studio_blendkit_worker.py')), task],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    # Worker owns subsequent status updates. Do not race its first write.
    return {'ok': True, 'task': task}


def download_file(file, destination, progress):
    from urllib.parse import urlparse
    source = _safe_url(file['downloadUrl'])
    path = urlparse(source).path
    if not path.startswith('/api/v1/downloads/'): raise ValueError('下载接口地址无效')
    data = _get(path[len('/api/v1'):], {'scene_uuid': str(uuid.uuid4())})
    url = _safe_url(data['filePath'])
    part = destination.with_suffix(destination.suffix + '.part')
    expected = int(file.get('fileUploadSize') or 0)
    if expected > 2 * 1024**3: raise ValueError('单个素材超过 2 GB，请选择较低分辨率版本')
    try:
        # Credentials go only to the API, never to signed asset hosts.
        with requests.get(url, stream=True, timeout=(15, 90), allow_redirects=False) as r:
            if not r.ok or r.is_redirect: raise RuntimeError('素材文件下载失败')
            count = 0
            with part.open('wb') as f:
                for chunk in r.iter_content(1024 * 256):
                    count += len(chunk)
                    if count > 2 * 1024**3: raise ValueError('素材文件超过大小限制')
                    f.write(chunk)
                    progress(count, expected)
        if expected and count != expected: raise RuntimeError('下载文件不完整，请重试')
        os.replace(part, destination)
    except requests.RequestException:
        raise RuntimeError('素材传输中断，请重新下载') from None
    return hashlib.sha256(destination.read_bytes()).hexdigest()
