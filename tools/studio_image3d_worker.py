"""Serialize geometry and PBR stages, publishing only a verified PBR GLB."""
import fcntl
import json
import os
import struct
import subprocess
import sys
import traceback
import time
from pathlib import Path

ROOT = Path('/data/avsynth/studio_image3d')
job = ROOT / sys.argv[1]
TOOLS = Path('/opt/ue5_synth/tools')
PBR_ROOT = '/data/avsynth/third_party/HunyuanPBR-low-vram'
PBR_CLI = PBR_ROOT + '/.venv/bin/hunyuan3d'
BLENDER = '/data/blender-4.2.23-linux-x64/blender'
current_stage = 'setup'

def update(state, **kw):
    tmp = job / 'status.tmp'
    tmp.write_text(json.dumps(dict(state=state, **kw), ensure_ascii=False), encoding='utf8')
    os.replace(tmp, job / 'status.json')

def run(cmd, stage, timeout, cwd=None, env=None):
    global current_stage
    current_stage = stage
    update('running', stage=stage)
    subprocess.run(cmd, cwd=cwd, env=env, check=True, timeout=timeout)

def wait_gpu_memory(min_free_mib=8500, timeout=1800):
    """Wait outside model processes; other applications can still use the GPU."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            result = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=memory.free',
                                     '--format=csv,noheader,nounits'],
                                    check=True, capture_output=True, text=True, timeout=10)
            free = int(result.stdout.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
            raise RuntimeError('无法查询 GPU 空闲显存，任务未启动') from exc
        if free >= min_free_mib:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError('等待 GPU 空闲显存超时：需要约 %.1f GiB，当前 %.1f GiB' % (min_free_mib/1024, free/1024))
        update('queued', stage='gpu_wait', message='等待 GPU 显存释放', free_mib=free, required_mib=min_free_mib)
        time.sleep(10)


def describe_failure(exc):
    if isinstance(exc, subprocess.TimeoutExpired): return '任务超时，请查看任务日志'
    if isinstance(exc, subprocess.CalledProcessError):
        try:
            text = (job / 'worker.log').read_text(encoding='utf8', errors='replace')[-120000:]
            for line in reversed(text.splitlines()):
                try:
                    event = json.loads(line)
                    err = event.get('error') or {}
                    message = str(err.get('message') or '') if isinstance(err, dict) else str(err)
                    if 'out of memory' in message.lower():
                        return 'GPU 显存不足，贴图生成失败；请等待其他 GPU 任务结束后重试。详情见任务日志。'
                    if message: return '生成阶段失败：' + message[:350]
                except (ValueError, AttributeError):
                    pass
        except OSError:
            pass
        return '生成阶段失败（退出码 %s），请查看任务日志' % exc.returncode
    return str(exc)


def verify_glb(path):
    with path.open('rb') as f:
        magic, version, length = struct.unpack('<4sII', f.read(12))
        size, kind = struct.unpack('<I4s', f.read(8))
        if magic != b'glTF' or version != 2 or kind != b'JSON' or length != path.stat().st_size:
            raise RuntimeError('生成的 GLB 格式不正确')
        doc = json.loads(f.read(size).decode('utf8').rstrip(' \x00'))
    for mat in doc.get('materials', []):
        pbr = mat.get('pbrMetallicRoughness', {})
        if 'baseColorTexture' in pbr and 'metallicRoughnessTexture' in pbr:
            return
    raise RuntimeError('生成模型缺少颜色或金属度/粗糙度贴图')

try:
    update('queued', stage='gpu_wait', message='等待 GPU 渲染队列')
    with open('/data/render_hybrid/.objtask.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        wait_gpu_memory()
        from PIL import Image
        with Image.open(job / 'input.png') as im:
            opaque = im.convert('RGBA').getchannel('A').getextrema()[0] == 255
        run([sys.executable, str(TOOLS / 'studio_image3d_shape.py'), str(job)], 'geometry', 600)
        env = os.environ.copy()
        env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        run([PBR_CLI, '--cache-dir', '/data/avsynth/pbr_test_cache', 'texture',
             '--mesh', str(job / 'shape.glb'), '--image', str(job / 'input.png'),
             '--output', str(job / 'paint')], 'texture', 1800, cwd=PBR_ROOT, env=env)
        run([BLENDER, '-b', '--python-exit-code', '7', '--python',
             str(TOOLS / 'studio_image3d_pbr_export.py'), '--', str(job)], 'packaging', 300)
        verify_glb(job / 'model.glb')
        update('completed', opaque_input=opaque, has_base_color=True,
               has_metallic_roughness=True, has_normal_texture=False,
               note='生成式 PBR 模型，未经过质量验收，不自动取得训练资格')
except Exception as e:
    traceback.print_exc()
    msg = describe_failure(e)
    update('failed', stage=current_stage, error=msg[:500])
