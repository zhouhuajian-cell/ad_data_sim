"""Persistent OBJ batches: parameter snapshots, independent per-clip pipeline."""
import copy,json,os,re,subprocess,sys,time,uuid
from pathlib import Path
import clip_task_api as api

ROOT=Path('/data/avsynth/obj_scene_batches')

def _path(job):
    if not re.fullmatch(r'objbatch_[0-9a-f]{32}',str(job or '')):raise ValueError('批量任务ID无效')
    return ROOT/job

def _write(folder,data):
    tmp=folder/'state.tmp';tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');os.replace(tmp,folder/'state.json')

def status(job):
    data=json.loads((_path(job)/'state.json').read_text(encoding='utf8'))
    pid=data.get('pid')
    if not pid:
        try:pid=int((_path(job)/'worker.pid').read_text())
        except (OSError,ValueError):pass
    if pid and data['phase'] not in ('done','failed'):
        try:
            live=Path('/proc/%d/stat'%pid).read_text().split(') ',1)[1][0]!='Z'
        except OSError:live=False
        if not live:data.update(phase='failed',error='批量调度进程中断；已生成任务仍保留在任务记录中')
    for item in data.get('clips',[]):
        if item.get('job') and not (Path(api.OUT)/item['job']/'task.json').exists():item['state']='deleted'
    return dict(data,ok=True)

def list_batches():
    if not ROOT.exists():return []
    out=[]
    for p in sorted(ROOT.glob('objbatch_*/state.json'),key=lambda x:x.stat().st_mtime,reverse=True)[:20]:
        try:out.append(status(p.parent.name))
        except (ValueError,OSError):pass
    return out

def create(body):
    import hashlib
    source=api.resolve(body.get('root'));setup=api.build_obj_setup(body);options=setup['body'];placements=setup['placements']
    country=api.country_code(body.get('country'));opacity=float(body.get('opacity_strength',1.5))
    if not 0<=opacity<=2:raise ValueError('不透明度强度无效')
    snapshot={k:copy.deepcopy(options[k]) for k in ('asset_mode','count','asset_id','asset_ids','placements','trajectory','allow_oncoming') if k in options}
    snapshot.update(country=country,opacity_strength=opacity,require_lidar_motion=True,reference_clip=str(body.get('reference_clip') or ''))
    digest=hashlib.sha256(json.dumps(snapshot,sort_keys=True).encode()).hexdigest()
    request_id=str(body.get('request_id') or uuid.uuid4().hex).replace('-','')
    if not re.fullmatch('[0-9a-f]{32}',request_id):raise ValueError('请求编号无效')
    job='objbatch_'+request_id;folder=_path(job);ROOT.mkdir(parents=True,exist_ok=True)
    try:folder.mkdir()
    except FileExistsError:
        data=status(job)
        if data['template_hash']!=digest or data['source']!=source:raise ValueError('请求编号已用于不同配置')
        return data
    data={'job':job,'module':'obj','phase':'starting','source':source,'source_input':body['root'],'snapshot':snapshot,'template_hash':digest,'versions':api.versions(),'created':time.time(),'clips':[],'scanned_dirs':0,'error':None}
    _write(folder,data)
    env=dict(os.environ,PYTHONPATH='/opt/ue5_synth/tools:/opt/ue5_synth/dashboard',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    try:
        with open(folder/'run.log','w') as log:
            proc=subprocess.Popen(['/opt/ad_mining/venv/bin/python','-u',str(Path(__file__).resolve()),job],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    except Exception as exc:
        data.update(phase='failed',error='启动批量任务失败：'+str(exc));_write(folder,data);raise
    # Worker owns all later state writes. PID goes in its own file to avoid races.
    (folder/'worker.pid').write_text(str(proc.pid));return dict(data,ok=True)

def iter_clips(root,progress=None,max_dirs=50000):
    root=os.path.realpath(root);stack=[root];count=0;found=0
    while stack:
        path=stack.pop();count+=1
        if count>max_dirs:raise ValueError('目录过大（超过50000层级节点），请指定更具体的数据目录')
        try:
            with os.scandir(path) as entries:dirs=sorted(e.name for e in entries if e.is_dir(follow_symlinks=False))
        except OSError as exc:raise ValueError('数据目录不可读：%s：%s'%(path,exc))
        if any(c in dirs for c in api.CAMS):found+=1;yield path
        else:stack.extend(os.path.join(path,d) for d in reversed(dirs))
        if progress and (count%25==0 or not stack):progress(count,found)

def discover(root,progress=None,max_clips=1000,max_dirs=50000):
    found=[]
    for path in iter_clips(root,progress,max_dirs):
        found.append(path)
        if len(found)>max_clips:raise ValueError('超过1000个clip，请拆分数据目录；本批尚未启动渲染')
    return sorted(found)

def input_info(raw):
    root=api.resolve(raw)
    if any(os.path.isdir(os.path.join(root,c)) for c in api.CAMS):
        return dict(api.inspect(root),kind='clip',input_path=raw,reference_clip=root)
    errors=[]
    for path in iter_clips(root):
        try:
            info=api.inspect(path)
            if not os.path.isfile(os.path.join(path,'lidar_hs_pandar128_topmiddle',info['first']+'.bin')):raise ValueError('缺少首帧点云')
            return dict(info,kind='batch',input_path=raw,reference_clip=path)
        except (ValueError,OSError,KeyError) as exc:
            errors.append(str(exc))
            if len(errors)>=200:raise ValueError('前200个clip均不能作为参考场景，请检查数据结构')
    raise ValueError('没有找到可预览的已解析clip'+('：'+errors[0] if errors else ''))


def _failed_clip(path,data,error):
    job='objtask_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6];out=Path(api.OUT)/job;out.mkdir(parents=True)
    meta={'job':job,'module':'obj','source':path,'country':data['snapshot']['country'],'created':time.time(),'versions':api.versions(),'frames':0,'pid':0,'failure':str(error),'batch_parent':data['job'],'scene_template_hash':data['template_hash']}
    (out/'task.json').write_text(json.dumps(meta,ensure_ascii=False));(out/'run.log').write_text(str(error));return job

def run(job):
    folder=_path(job);data=json.loads((folder/'state.json').read_text());data.update(pid=os.getpid(),phase='scanning');_write(folder,data)
    try:
        def progress(n,clips):data.update(scanned_dirs=n,found=clips);_write(folder,data)
        clips=discover(data['source'],progress)
        if not clips:raise ValueError('目录中没有发现前向相机clip')
        data.update(phase='preparing',clips=[{'path':p,'state':'pending','job':None} for p in clips]);_write(folder,data)
        for item in data['clips']:
            try:
                body=copy.deepcopy(data['snapshot']);body.update(path=item['path'],batch_parent=job,scene_template_hash=data['template_hash'])
                result=api.start(body,defer=True);child=result['job'];mp=Path(result['out'])/'task.json';meta=json.loads(mp.read_text());meta['batch_worker_pid']=os.getpid();mp.write_text(json.dumps(meta,ensure_ascii=False))
                item.update(job=child,state='queued',frames=result['frames'],created=meta['created'],versions=meta.get('versions'))
            except Exception as exc:item.update(job=_failed_clip(item['path'],data,str(exc)),state='failed',error=str(exc),frames=0,created=time.time())
            _write(folder,data)
        data['phase']='rendering';_write(folder,data)
        for item in data['clips']:
            if item['state']!='queued':continue
            # Deleted queued tasks are honoured; they are not recreated.
            if not (Path(api.OUT)/item['job']/'task.json').exists():item.update(state='deleted');_write(folder,data);continue
            try:
                api.launch_deferred(item['job']);item.update(state='running',versions=api.versions());_write(folder,data)
                while True:
                    state=api.status(item['job']);item.update(state=state['state'],done=state['done'],error=state.get('error'));_write(folder,data)
                    if state['state']!='running':break
                    time.sleep(3)
            except Exception as exc:item.update(state='failed',error=str(exc));_write(folder,data)
        data.update(phase='done',finished=time.time());_write(folder,data)
    except Exception as exc:
        data.update(phase='failed',error=str(exc),finished=time.time());_write(folder,data);raise

if __name__=='__main__':run(sys.argv[1])
