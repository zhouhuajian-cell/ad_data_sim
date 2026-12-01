"""Isolated, serialized Hunyuan geometry-preview jobs."""
import fcntl
import io
import json
import os
import re
import subprocess
import uuid
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path('/data/avsynth/studio_image3d')
PYTHON = '/data/avsynth/venvs/hunyuan3d/bin/python'
WORKER = '/opt/ue5_synth/tools/studio_image3d_worker.py'

def job_dir(task):
    if not re.fullmatch(r'[0-9a-f]{32}', task or ''):
        raise ValueError('任务编号无效')
    path = ROOT / task
    if not path.is_dir():
        raise ValueError('任务不存在')
    return path

def prepare_upload(raw, preprocess=True):
    if not raw or len(raw) > 20 * 1024 * 1024:
        raise ValueError('图片为空或超过 20 MB')
    with Image.open(io.BytesIO(raw)) as img:
        if img.format not in ('PNG', 'JPEG', 'WEBP'):
            raise ValueError('只支持 PNG、JPG 或 WebP')
        if img.width * img.height > 30000000:
            raise ValueError('图片尺寸过大')
        original = ImageOps.exif_transpose(img).convert('RGBA')
        if min(original.size) < 256:
            raise ValueError('图片短边至少需要 256 像素')
        original.thumbnail((2048, 2048))
    if preprocess:
        from studio_image_preprocess import prepare_image
        prepared, diagnostics = prepare_image(original)
    else:
        prepared = original.copy()
        diagnostics = {'mode':'original', 'warnings':[], 'removed_pixels':0}
    return original, prepared, diagnostics


def preview_input(raw):
    import base64
    _, prepared, diagnostics = prepare_upload(raw)
    buf = io.BytesIO()
    prepared.save(buf, format='PNG')
    return {'ok': True, 'png_base64': base64.b64encode(buf.getvalue()).decode('ascii'),
            'preprocess': diagnostics}


def submit(raw, preprocess=False):
    original, prepared, diagnostics = prepare_upload(raw, preprocess=preprocess)
    task = uuid.uuid4().hex
    path = ROOT / task
    path.mkdir(parents=True, mode=0o700)
    original.save(path / 'original.png')
    prepared.save(path / 'input.png')
    (path / 'preprocess.json').write_text(json.dumps(diagnostics, ensure_ascii=False), encoding='utf8')
    (path / 'status.json').write_text(json.dumps({'state':'queued'}), encoding='utf8')
    with open(path / 'worker.log', 'ab') as log:
        subprocess.Popen([PYTHON, WORKER, task], stdin=subprocess.DEVNULL,
                         stdout=log, stderr=log, start_new_session=True)
    return {'ok': True, 'task': task, 'preprocess': diagnostics}

def status(task):
    path = job_dir(task)
    result = dict(json.loads((path / 'status.json').read_text(encoding='utf8')), ok=True)
    meta = path / 'preprocess.json'
    if meta.is_file(): result['preprocess'] = json.loads(meta.read_text(encoding='utf8'))
    return result

def model(task):
    path = job_dir(task)
    if status(task).get('state') != 'completed' or not (path / 'model.glb').is_file():
        raise ValueError('模型尚未生成')
    return str(path / 'model.glb')


def task_counts():
    counts = {'running': 0, 'queued': 0}
    alive = set()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit(): continue
        try:
            args = (proc / 'cmdline').read_bytes().split(b'\0')
            if any(b'studio_image3d_worker.py' in a for a in args):
                alive.update(a.decode('ascii', errors='ignore') for a in args if re.fullmatch(rb'[0-9a-f]{32}', a))
        except OSError: continue
    if ROOT.is_dir():
        for child in ROOT.iterdir():
            if not child.is_dir() or not re.fullmatch(r'[0-9a-f]{32}', child.name) or child.name not in alive: continue
            try:
                state = json.loads((child / 'status.json').read_text(encoding='utf8')).get('state')
                if state in counts: counts[state] += 1
            except (OSError, ValueError): continue
    try:
        import studio_blendkit
        downloaded=studio_blendkit.tasks()
        for task in downloaded['items']:
            if task.get('state') in counts: counts[task['state']] += 1
    except (ImportError, OSError, ValueError): pass
    return {'ok': True, 'active': counts['running'] + counts['queued'], **counts}
