"""Validated per-clip export. Sources are read-only; metadata is never fabricated."""
import argparse,copy,glob,hashlib,json,math,os,re,shutil,tempfile,time
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np


def read_json(path):
 with open(path,encoding='utf-8') as f:return json.load(f)

def save_json(path,data):
 with open(path,'w',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)

def copy_file(src,dst,required=True):
 if not os.path.isfile(src):
  if required:raise ValueError('缺少来源文件：'+src)
  return False
 os.makedirs(os.path.dirname(dst),exist_ok=True);shutil.copy2(src,dst);return True

def frame_et(src_jpg,dst_jpg):
 # .jpg.et is capture metadata, not an Excel workbook. Never regenerate it.
 return copy_file(src_jpg+'.et',dst_jpg+'.et',required=False)

def assert_bbox(box,width,height):
 b=np.asarray(box,float)
 if b.shape!=(4,) or not np.isfinite(b).all() or not (0<=b[0]<b[2]<=width and 0<=b[1]<b[3]<=height):raise ValueError('无效或越界的标注框')
 return b

def _tree_signature(node):
 return [(n.tag,dict(n.attrib),(n.text or '').strip()) for n in node.iter()]

def export_obj_frame(job,ann_path,packet):
 from export_to_label import export_annotation
 ann=read_json(ann_path);stem=ann['frame'];manifest=read_json(os.path.join(job,'trajectory_manifest.json'));source=manifest['source_clip'];camera=ann['telemetry']['camera']
 camera_sim=os.path.join(packet,camera+'_sim');label_sim=os.path.join(packet,'label_lidar_hs_pandar128_topmiddle_sim')
 os.makedirs(camera_sim,exist_ok=True);os.makedirs(label_sim,exist_ok=True)
 with tempfile.TemporaryDirectory(dir=packet,prefix='.frame-') as temp:
  xml,count=export_annotation(ann_path,temp,image_space='original')
  for suffix in ['.xml','_ctrl.txt','_export.json']:copy_file(os.path.join(temp,stem+suffix),os.path.join(label_sim,stem+suffix))
  jpg=os.path.join(camera_sim,stem+'.jpg');copy_file(os.path.join(temp,stem+'.jpg'),jpg)
  has_et=frame_et(os.path.join(source,camera,stem+'.jpg'),jpg)
 # Byte-preserved original data beside _sim directories.
 copy_file(os.path.join(source,camera,stem+'.jpg'),os.path.join(packet,camera,stem+'.jpg'))
 frame_et(os.path.join(source,camera,stem+'.jpg'),os.path.join(packet,camera,stem+'.jpg'))
 src_xml=read_json(os.path.join(label_sim,stem+'_export.json'))['source_xml']
 copy_file(src_xml,os.path.join(packet,'label_lidar_hs_pandar128_topmiddle',stem+'.xml'))
 copy_file(os.path.splitext(src_xml)[0]+'_ctrl.txt',os.path.join(packet,'label_lidar_hs_pandar128_topmiddle',stem+'_ctrl.txt'),False)
 cloud=os.path.join(source,'lidar_hs_pandar128_topmiddle',stem+'.bin')
 copy_file(cloud,os.path.join(packet,'lidar_hs_pandar128_topmiddle',stem+'.bin'))
 copy_file(cloud+'.et',os.path.join(packet,'lidar_hs_pandar128_topmiddle',stem+'.bin.et'),False)
 a=ET.parse(src_xml).find('CaptureInfo');b=ET.parse(os.path.join(label_sim,stem+'.xml')).find('CaptureInfo')
 if _tree_signature(a)!=_tree_signature(b):raise ValueError('CaptureInfo 未与原 XML 一致')
 return {'frame':stem,'synthetic_objects':count,'capture_info_preserved':True,'image_space':'original_distorted','capture_et_preserved':has_et,'lidar_synthetic':False}


def sign_attributes(obj,country=None):
 # Prefer explicit verified schema attributes supplied by the material.
 supplied=obj.get('label_attributes') or obj.get('xml_attributes')
 if supplied:
  attrs={str(k):str(v) for k,v in supplied.items()}
  if not attrs.get('shape') or not attrs.get('firstAttribute'):raise ValueError('标牌素材缺少形状/语义属性')
  return attrs
 cls=str(obj.get('class') or '')
 # Curated TH materials have verified circular regulatory silhouettes. Other
 # countries must provide explicit material shape/schema instead of inheriting
 # TH/CN defaults (e.g. US speed-limit signs are rectangular).
 shape=str(obj.get('target_shape') or obj.get('shape') or '').upper()
 aliases={'ROUND':'CIRCLE','RECT':'RECTANGLE','SQUARE':'RECTANGLE'}
 shape=aliases.get(shape,shape)
 if not shape and country=='TH':shape='CIRCLE'
 if shape not in ('CIRCLE','TRIANGLE','RECTANGLE','DIAMOND','OCTAGON'):
  raise ValueError('缺少该国家素材的明确标牌形状/交付属性：'+str(country)+' / '+cls)
 speed=re.fullmatch(r'speed_limit_(\d+)',cls)
 if speed:
  value=int(speed.group(1))
  if not 1<=value<=300:raise ValueError('限速值无效')
  return {'shape':shape,'firstAttribute':'LIMIT','fValue':str(value),'LimitType':'SPEED','semanticClass':cls}
 shapes={'mandatory_keep_left','mandatory_keep_right','mandatory_turn_left','mandatory_turn_right','mandatory_go_straight'}
 prohibits={'prohibition_no_right','prohibition_no_left','prohibition_no_u_turn','prohibition_no_entry','prohibition_no_trucks','prohibition_no_overtaking'}
 if cls in shapes:return {'shape':shape,'firstAttribute':'INDICATION','semanticClass':cls}
 if cls in prohibits:return {'shape':shape,'firstAttribute':'PROHIBIT','semanticClass':cls}
 raise ValueError('素材缺少可核实的交付语义，不能默认当成限速牌：'+cls)

def export_tsr_frame(job,ann_path,out):
 ann=read_json(ann_path);image=ann.get('image');source=ann.get('source_path')
 if not image or os.path.basename(image)!=image or not source:raise ValueError('TSR 缺少同帧来源/输出图像')
 sim=os.path.join(job,image);img=cv2.imread(sim)
 if img is None:raise ValueError('TSR 仿真图不存在')
 h,w=img.shape[:2]
 if (w,h)!=(ann.get('width'),ann.get('height')):raise ValueError('TSR 图像/标注尺寸不一致')
 task_path=os.path.join(job,'task.json');country=read_json(task_path).get('country') if os.path.isfile(task_path) else None
 stem=os.path.splitext(os.path.basename(source))[0];original_xml=ann.get('source_xml') or os.path.splitext(source)[0]+'.xml'
 has_gt=os.path.isfile(original_xml)
 root=ET.parse(original_xml).getroot() if has_gt else ET.Element('Image')
 li=root.find('LabelInfo')
 if li is None:li=ET.SubElement(root,'LabelInfo')
 group=li.find('TrafficSign')
 if group is None:group=ET.SubElement(li,'TrafficSign')
 old=list(group.findall('Object'));used={o.get('ID') for o in old};removed=set()
 for o in ann.get('objects') or []:
  box=assert_bbox(o.get('bbox') or o.get('bbox2d'),w,h);attrs=sign_attributes(o,country)
  if has_gt:
   source_box=assert_bbox(o.get('source_bbox') or box,w,h);matches=[]
   for node in old:
    try:b=np.array([float(node.get(k)) for k in ('edgePts00X','edgePts00Y','edgePts01X','edgePts01Y')])
    except (ValueError,TypeError):continue
    inter=np.maximum(0,np.minimum(source_box[2:],b[2:])-np.maximum(source_box[:2],b[:2])).prod();union=np.prod(source_box[2:]-source_box[:2])+np.prod(b[2:]-b[:2])-inter
    if union>0 and inter/union>.5:matches.append(node)
   if len(matches)!=1 or id(matches[0]) in removed:raise ValueError('TSR 原始标注替换关系不唯一')
   group.remove(matches[0]);removed.add(id(matches[0]))
  # No invented RELEASE/SPEED/NonMotorizedArea attributes on unrelated signs.
  attrs.update({'isVirtualScene':'true','labelType':'POS','definition':str(o.get('definition') or 'unverified')})
  idx=1
  while str(idx) in used:idx+=1
  used.add(str(idx));attrs['ID']=str(idx)
  for k,v in zip(('edgePts00X','edgePts00Y','edgePts01X','edgePts01Y'),box):attrs[k]='%.2f'%v
  ET.SubElement(group,'Object',attrs)
 group.set('Amount',str(len(group.findall('Object'))));os.makedirs(out,exist_ok=True)
 ET.ElementTree(root).write(os.path.join(out,stem+'.xml'),encoding='utf-8',xml_declaration=True)
 copy_file(sim,os.path.join(out,stem+'.jpg'));frame_et(source,os.path.join(out,stem+'.jpg'))
 save_json(os.path.join(out,stem+'_export.json'),{'source_image':source,'source_xml':original_xml if has_gt else None,'labels_complete':has_gt,'existing_detector_proposals':ann.get('existing_objects',[]),'training_eligible':bool(ann.get('training_eligible',False)) and has_gt,'target_classes':[o.get('class') for o in ann.get('objects',[])],'semantic_note':'Only known target semantics emitted; no fabricated unrelated taxonomy fields'})
 return {'frame':stem,'objects':len(ann.get('objects') or []),'labels_complete':has_gt,'training_eligible':bool(ann.get('training_eligible',False)) and has_gt}


def _gnd_context(job):
 from gnd_clip_world import calibration,build_reference_path
 from gnd_asset_render import load_asset_tex,load_asset_meta
 from gnd_world_style import prepare_texture
 cfg=read_json(os.path.join(job,'config.json'));source=cfg['source'];pp=cfg['params'];manifest=read_json(os.path.join(job,'trajectory_manifest.json'));poses=read_json(os.path.join(job,'ego_trajectory.json'))['poses'];K,D,Tcb=calibration(source)
 path,smax=build_reference_path([np.asarray(p) for p in poses],manifest['ground_z']);key=pp['mat'];texkey=key.replace('lane_dashed_','lane_solid_') if key in ('lane_dashed_white','lane_dashed_yellow') else key
 tex=load_asset_tex(texkey);meta=load_asset_meta(key)
 if tex is None or meta is None:raise ValueError('原渲染素材已缺失')
 tex=prepare_texture(tex,float(pp.get('wear',.35)),float(pp.get('dirt',.25)),key)
 cams=[c for c in ('cam_st_x2f_front','cam_st_x8d_front','cam_ld_x8d_front','cam_hk_x8b_front') if os.path.isdir(os.path.join(source,c))]
 if len(cams)!=1:raise ValueError('GND 相机来源不唯一')
 return dict(source=source,pp=pp,poses=poses,K=K,D=D,Tcb=Tcb,path=path,smax=smax,tex=tex,meta=meta,camera=cams[0],manifest=manifest)

def export_gnd_frame(job,ann_path,out,ctx):
 from gnd_clip_world import paint
 from scipy.ndimage import distance_transform_edt
 import yaml
 ann=read_json(ann_path);s=ann.get('frame');i=ann.get('index')
 if not isinstance(i,int) or not 0<=i<len(ctx['poses']):raise ValueError('GND 缺少帧位姿索引')
 if ann.get('params')!=ctx['pp']:raise ValueError('GND 任务参数与逐帧渲染参数不一致')
 source=ctx['source'];rawpath=os.path.join(source,ctx['camera'],s+'.jpg');raw=cv2.imread(rawpath);sim=cv2.imread(os.path.join(job,s+'_gnd.jpg'));mask=cv2.imread(os.path.join(job,'synthetic_masks',s+'.png'),0)
 if raw is None or sim is None or mask is None or raw.shape!=sim.shape or mask.shape!=raw.shape[:2]:raise ValueError('GND 原图/仿真图/可见掩码缺失或尺寸不一致')
 semantic_path=ann.get('semantic_mask')
 if semantic_path:
  if os.path.isabs(semantic_path) or '..' in Path(semantic_path).parts:raise ValueError('invalid semantic mask path')
  labels=cv2.imread(os.path.join(job,semantic_path),0)
  if labels is None or labels.shape!=mask.shape or not np.isin(labels,[0,1,2]).all():raise ValueError('invalid semantic class mask')
 else:
  _,_,labels=paint(np.zeros_like(sim),ctx['K'],ctx['Tcb'],np.asarray(ctx['poses'][i]),ctx['tex'],ctx['meta'],ctx['pp'],ctx['path'],ctx['smax'],return_semantics=True)
 visible=mask>0
 if visible.any():
  if not labels.any():raise ValueError('GND 渲染标签重建失败')
  dist,indices=distance_transform_edt(labels==0,return_indices=True)
  if np.any(visible & (dist>4.)):raise ValueError('GND 标签投影与原可见掩码不匹配，素材或管线可能已变化')
  labels[visible]=labels[tuple(a[visible] for a in indices)]
 labels[~visible]=0
 # The renderer contains solid boundaries AND dashed centre lines. Binary
 # synthetic_masks is not seg_lane; per-placement classes are replayed above.
 palette=np.array([[0,0,0],[0,255,0],[232,35,244]],np.uint8)  # BGR
 seg=palette[labels];K,D=ctx['K'],ctx['D'];h,w=raw.shape[:2]
 if len(D) and np.any(D):
  yy,xx=np.indices((h,w),dtype=np.float32);coords=np.stack((xx,yy),-1).reshape(-1,1,2);uv=cv2.undistortPoints(coords,K,D,P=K).reshape(h,w,2)
  sim=cv2.remap(sim,uv[:,:,0],uv[:,:,1],cv2.INTER_LINEAR);seg=cv2.remap(seg,uv[:,:,0],uv[:,:,1],cv2.INTER_NEAREST)
  valid=(uv[:,:,0]>=0)&(uv[:,:,0]<=w-1)&(uv[:,:,1]>=0)&(uv[:,:,1]<=h-1);sim[~valid]=raw[~valid];seg[~valid]=0
 packet=os.path.join(out,s)
 for d in ('img_ori','img_rec','seg_lane'):os.makedirs(os.path.join(packet,d),exist_ok=True)
 copy_file(rawpath,os.path.join(packet,'img_ori',s+'.jpg'));frame_et(rawpath,os.path.join(packet,'img_ori',s+'.jpg'))
 if not cv2.imwrite(os.path.join(packet,'img_rec',s+'.jpg'),sim,[cv2.IMWRITE_JPEG_QUALITY,98]):raise IOError('GND image write failed')
 frame_et(rawpath,os.path.join(packet,'img_rec',s+'.jpg'))
 if not cv2.imwrite(os.path.join(packet,'seg_lane',s+'.png'),seg):raise IOError('GND seg write failed')
 yaml_source=os.path.join(source,'parameter_yaml')
 if not os.path.isdir(yaml_source):raise ValueError('GND 原始标定缺失')
 shutil.copytree(yaml_source,os.path.join(packet,'parameter_yaml'))
 complete=False  # Existing GND jobs have labels_complete=false; do not lie.
 meta={'frame':s,'source_image':rawpath,'image_space':'original_distorted','calibration_preserved':True,'mask_source':'same-placement world projection, intersected with original visible mask','palette_rgb':{'background':[0,0,0],'edge':[0,255,0],'dash_or_marking':[244,35,232]},'labels_complete':complete,'training_eligible':False,'training_blockers':['original_ground_truth_not_merged'],'original_pose_info':ctx['manifest'].get('pose_info')}
 save_json(os.path.join(packet,'export_metadata.json'),meta)
 return {'frame':s,'labels_complete':complete,'training_eligible':False,'synthetic_pixels':int(visible.sum())}


def export_job(module,job_dir,out_root,limit=0):
 if module not in ('obj','tsr','gnd'):raise ValueError('unknown module')
 job_dir=os.path.realpath(job_dir);job=os.path.basename(job_dir);base=os.path.join(os.path.abspath(out_root),module.upper());os.makedirs(base,exist_ok=True)
 files=sorted(glob.glob(os.path.join(job_dir,'annotations','*.json')))
 rendered_manifest=os.path.join(job_dir,'trajectory_manifest.json')
 if module in ('obj','gnd') and os.path.isfile(rendered_manifest):
  declared=read_json(rendered_manifest);expected=declared.get('frames_requested',declared.get('frames_total'))
  if expected is not None and int(expected)!=len(files):raise ValueError('逐帧标注数量与任务总帧数不一致')
 if limit:files=files[:limit]
 if not files:raise ValueError('无逐帧标注，不能导出空包')
 stage=tempfile.mkdtemp(prefix='.'+job+'-',dir=base);records=[];errors=[];ctx=None
 try:
  if module=='obj':
   m=read_json(os.path.join(job_dir,'trajectory_manifest.json'));source=m['source_clip'];packet=os.path.join(stage,os.path.basename(source));os.makedirs(packet)
   if os.path.commonpath([os.path.realpath(source),os.path.realpath(base)])==os.path.realpath(source):raise ValueError('交付输出不能位于网盘源片段内部')
   for name in ('unitTaskFilesIdx.json',):copy_file(os.path.join(source,name),os.path.join(packet,name),False)
  elif module=='gnd':ctx=_gnd_context(job_dir)
  seen=set()
  for ap in files:
   try:
    if module=='obj':r=export_obj_frame(job_dir,ap,packet)
    elif module=='tsr':r=export_tsr_frame(job_dir,ap,stage)
    else:r=export_gnd_frame(job_dir,ap,stage,ctx)
    if r['frame'] in seen:raise ValueError('重复时间戳输出，拒绝覆盖同名帧')
    seen.add(r['frame']);records.append(r)
   except Exception as exc:errors.append({'frame':os.path.basename(ap),'error':str(exc)})
  report={'schema':2,'module':module,'job':job,'complete':len(records)==len(files) and not bool(limit),'subset_export':bool(limit),'frames_expected':len(files),'frames_exported':len(records),'errors':errors,'frames':records,'training_eligible':False,'note':'Dataset export correctness does not replace annotation/appearance review. Original LiDAR contains no synthetic returns.'}
  save_json(os.path.join(stage,'export_manifest.json'),report)
  if errors:
   fail=os.path.join(base,job+'_export_errors_'+str(time.time_ns())+'.json');save_json(fail,report);shutil.rmtree(stage)
   return {'ok':False,'module':module,'job':job,'count':len(records),'total':len(files),'error':'导出校验失败，未发布不完整数据包','failure_report':fail,'failures':errors[:10]}
  if module=='obj':
   # Preserve the original optional context without modifying source content.
   video=os.path.join(source,'sensor_video_result')
   if os.path.isdir(video):shutil.copytree(video,os.path.join(packet,'sensor_video_result'))
  target=os.path.join(base,job)
  if os.path.exists(target):target+='_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns()%1000000)
  os.replace(stage,target)
  return {'ok':True,'module':module,'job':job,'count':len(records),'total':len(files),'out':target,'manifest':os.path.join(target,'export_manifest.json'),'training_eligible':False,'warning':'导出结构/来源已校验；训练资格与原始标注完整性请查看 export_manifest.json'}
 except BaseException:
  if os.path.isdir(stage):shutil.rmtree(stage)
  raise


def main():
 p=argparse.ArgumentParser();p.add_argument('--module',required=True,choices=['obj','tsr','gnd']);p.add_argument('--job-dir',required=True);p.add_argument('--out',required=True);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
 try:r=export_job(a.module,a.job_dir,a.out,a.limit)
 except Exception as e:r={'ok':False,'error':str(e),'module':a.module}
 print(json.dumps(r,ensure_ascii=False));return 0 if r.get('ok') else 1

if __name__=='__main__':raise SystemExit(main())
