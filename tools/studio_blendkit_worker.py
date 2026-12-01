"""Persistent serialized downloads, followed by a separate studio review."""
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import studio_blendkit as bk


def run(task):
    folder = bk.task_dir(task)
    state = json.loads((folder / 'status.json').read_text())
    state['pid'] = os.getpid()
    def update(**values):
        state.update(values)
        bk.write_status(folder, **state)
    update(state='queued')
    with (bk.ROOT / '.download.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        update(state='running', message='获取素材信息')
        try:
            a = bk.asset(state['asset_id'])
            card = bk._card(a)
            # Only retain provenance, never signed URLs or account response data.
            (folder / 'asset.json').write_text(json.dumps(card, ensure_ascii=False, indent=2))
            update(name=card['name'], kind=a['assetType'], license=a.get('license'))
            files = a.get('files', [])
            # The catalog calls originals "blend" even for HDR/EXR assets.
            # Select a practical map resolution without downloading a GB original.
            preferred = ('resolution_2K', 'blend') if a['assetType'] == 'hdr' else (('resolution_4K', 'blend') if a['assetType'] == 'material' else ('blend',))
            native = next((f for kind in preferred for f in files if f['fileType'] == kind), None)
            if not native: raise ValueError('此素材缺少可下载的原生文件')
            last = [0.]
            def progress(done, total):
                if time.monotonic() - last[0] > 1:
                    update(message='下载原生素材', bytes_done=done, bytes_total=total,
                           progress=min(85, int(85 * done / max(total, done, 1))))
                    last[0] = time.monotonic()
            suffix = Path(native.get('filename', '')).suffix.lower()
            if suffix not in ('.blend', '.hdr', '.exr'): raise ValueError('源文件格式不受支持')
            source = folder / ('source' + suffix)
            for attempt in range(3):
                try:
                    sha = bk.download_file(native, source, progress)
                    break
                except RuntimeError:
                    if attempt == 2: raise
                    update(message='连接中断，正在重试')
            if a['assetType'] == 'model':
                update(message='准备模型预览', progress=90)
                glb = folder / 'source.glb'
                gltf = next((f for f in files if f['fileType'] == 'gltf'), None)
                if gltf and int(gltf.get('fileUploadSize') or 0) <= 30*1024**2:
                    bk.download_file(gltf, glb, lambda *_: None)
                else:
                    script = Path(__file__).with_name('blendkit_export_preview.py')
                    with (folder / 'convert.log').open('w') as log:
                        subprocess.run(['/data/blender-4.2.23-linux-x64/blender', '-b', '--factory-startup',
                                        '--disable-autoexec', '-t', '4', '--python-exit-code', '7',
                                        '--python', str(script), '--', str(source), str(glb)],
                                       stdout=log, stderr=log, timeout=600, check=True)
                import studio_safe
                data = studio_safe.upload(glb.read_bytes())
                stage = Path(studio_safe.STAGE) / data['task']
                shutil.copy2(source, stage / 'source.blend')
                (stage / 'blendkit.json').write_text(json.dumps(dict(card, source_sha256=sha), ensure_ascii=False))
                update(studio_task=data['task'], model_url='/api/blendkit/model?task=' + task,
                       source_url=card['url'], source_name=card['name'], suggested_class=card['suggested_class'],
                       source_dimensions=card['dimensions'])
            update(state='completed', progress=100, message='模型已就绪，请检查朝向与实际尺寸' if a['assetType'] == 'model' else '素材包已保存，可在记录中下载',
                   cache_path=str(source), source_filename=source.name, sha256=sha)
        except Exception as exc:
            # Do not serialize exception URLs/headers, which may contain signed credentials.
            error = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else '下载或模型转换失败，请检查服务器任务日志'
            update(state='failed', error=error[:300], message='下载失败')


if __name__ == '__main__': run(sys.argv[1])
