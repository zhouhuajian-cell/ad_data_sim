"""Delete one completed task's generated files; never accept a source path."""
import json
import os
import re
import shutil
from pathlib import Path


def delete_task(job, tsr_root='/data/render/tsr_v3_10'):
    if not re.fullmatch(r'(?:[A-Za-z][A-Za-z0-9]*_\d{8}_\d{6}(?:_[A-Za-z0-9]+)?|[0-9a-f]{10}|obj3d_[0-9a-f]{10})', job or ''):
        raise ValueError('任务编号无效')
    roots = [Path('/data/render_hybrid'), Path(tsr_root)]
    candidates = []
    for root in roots:
        for name in (job, 'walk_' + job):
            p = root / name
            if p.exists():
                if p.is_symlink() or p.resolve().parent != root.resolve():
                    raise ValueError('不允许删除链接或源数据目录')
                candidates.append(p)
    for p in candidates:
        for name in ('task.json', 'summary.json'):
            try:
                meta = json.loads((p/name).read_text(encoding='utf8'))
            except (OSError, ValueError): continue
            pid = int(meta.get('pid') or 0)
            if pid:
                try:
                    stat = Path('/proc/%d/stat' % pid).read_text()
                    cmd = Path('/proc/%d/cmdline' % pid).read_bytes()
                    if stat.split(') ', 1)[1][0] != 'Z' and (str(p).encode() in cmd or job.encode() in cmd):
                        raise ValueError('任务仍在运行，请结束后再删除')
                except OSError: pass
    files = [Path('/tmp') / ('prescreen_' + job + '.json'),
             Path('/tmp') / ('prescreen_prog_' + job + '.json'),
             Path('/tmp') / ('prescreen_thumbs_' + job)]
    for root in roots[1:]:
        files.extend(root / ('walk_' + job + suffix) for suffix in ('_progress.json', '.log', '_config.json'))
    deleted=[]
    for p in candidates + files:
        if not p.exists(): continue
        if p.is_symlink(): raise ValueError('不允许删除链接')
        if p.is_dir(): shutil.rmtree(p)
        else: p.unlink()
        deleted.append(str(p))
    if not deleted: raise ValueError('服务器未找到该任务产出；记录未删除')
    return {'ok':True, 'deleted':deleted}
