"""Calibrated first-frame scene for OBJ placement editing."""
import base64, os
import cv2
import numpy as np


def scene(raw, index=0):
    from clip_task_api import inspect
    from label_gate import list_clip_frames, load_frame_labels
    from lidar_depth_core import load_points, fit_ground_plane
    from obj_scene_batch import input_info
    source = input_info(raw)
    frames = list_clip_frames(source['path'])
    index=int(index)
    if not 0<=index<len(frames):raise ValueError('帧号超出范围')
    image, xml = frames[index]
    cam = load_frame_labels(source['path'], xml_path=xml)['camera']
    from obj_scene_lighting import from_file
    first_image=frames[0][0];lighting=from_file(first_image,os.path.getmtime(first_image))
    im = cv2.imread(image)
    if im is None: raise ValueError('无法读取场景图像')
    k = np.asarray(cam['K'], float); r = np.asarray(cam['R'], float); t = np.asarray(cam['t'], float).reshape(3)
    dist = np.asarray(cam.get('distortion') or [], float)
    if dist.size: im = cv2.undistort(im, k, dist, None, k)
    stem = os.path.splitext(os.path.basename(image))[0]
    cloud = os.path.join(source['path'], 'lidar_hs_pandar128_topmiddle', stem + '.bin')
    plane = fit_ground_plane(load_points(cloud)[:, :3])
    if not plane or not plane.get('sane'): raise ValueError('首帧路面拟合无效，不能进行场景摆放')
    n = np.array(plane['normal']); d = float(plane['offset'])
    a,b,c = -n[0]/n[2], -n[1]/n[2], -d/n[2]
    scale = min(1., 1280/im.shape[1]); im = cv2.resize(im, None, fx=scale, fy=scale)
    k[:2] *= scale
    projection = k @ np.column_stack([r,t])
    h = k @ np.column_stack([r[:,0]+a*r[:,2], r[:,1]+b*r[:,2], t+c*r[:,2]])
    if abs(np.linalg.det(h)) < 1e-8: raise ValueError('地面投影退化')
    ok, png = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY,90])
    if not ok: raise ValueError('场景编码失败')
    return {'ok':True,'lighting':lighting,'image':'data:image/jpeg;base64,'+base64.b64encode(png).decode(),
            'width':im.shape[1],'height':im.shape[0], 'homography':h.tolist(),
            'inverse':np.linalg.inv(h).tolist(),'projection':projection.tolist(),
            'ground':[a,b,c], 'frame':stem, 'path':raw,'reference_clip':source['reference_clip'],'input_kind':source['kind'], 'camera':{'K':k.tolist(),'R':r.tolist(),'t':t.tolist()}}


def _preview_context(raw, placements):
    from clip_task_api import resolve, assets, normalize_placements
    from label_gate import list_clip_frames
    from obj_clip_trajectory import stable_seed
    from obj_scene_motion import compute_obj_poses
    from lidar_depth_core import load_points, fit_ground_plane
    from cloud_collision import extract_obstacle_points
    from smooth_track import plan_manual_tracks
    library={a['uid']:a for a in assets()}; specs=[]
    for p in normalize_placements(placements, library):
        asset=library[p['uid']]
        specs.append({'placement':dict(p),'lwh':asset['lwh'],'class':asset['class']})
    root=resolve(raw); frames=list_clip_frames(root); stems=[os.path.splitext(os.path.basename(im))[0] for im,x in frames]
    key='%016x'%stable_seed(root,*stems); poses,_=compute_obj_poses(root,stems,cache_path='/data/avsynth/cache/ego_motion/'+key+'.json')
    obstacles={}; planes={}
    for stem in stems:
        cloud=os.path.join(root,'lidar_hs_pandar128_topmiddle',stem+'.bin')
        xyz=load_points(cloud)[:,:3];plane=fit_ground_plane(xyz)
        if not plane or not plane.get('sane'):raise ValueError('第%s帧地面拟合无效'%stem)
        planes[stem]=plane;obstacles[stem]=extract_obstacle_points(xyz,plane)
        from smooth_track import collect_world_road
        planes.setdefault('_world_ground_chunks',[]).append(collect_world_road(xyz,plane,np.linalg.inv(np.asarray(poses[stems[0]]))@np.asarray(poses[stem])))
    return root,frames,stems,poses,obstacles,planes,specs


def preflight(raw, placements):
    from smooth_track import plan_manual_tracks
    root,frames,stems,poses,obstacles,planes,specs=_preview_context(raw,placements)
    try:
        plans=plan_manual_tracks(poses,stems,obstacles,planes,specs)
    except ValueError as exc:
        import copy
        for dx,dy in [(v,0.) for v in (.5,-.5,1.,-1.,2.,-2.,3.,-3.)]+[(0.,v) for v in (.5,-.5,1.,-1.)]:
            candidate=copy.deepcopy(specs)
            for q in candidate:
                q['placement']['x']=float(q['placement']['x'])+dx;q['placement']['y']=float(q['placement']['y'])+dy
                if q['placement'].get('route'):q['placement']['route']=[[x+dx,y+dy] for x,y in q['placement']['route']]
            if any(not 2<=q['placement']['x']<=200 or abs(q['placement']['y'])>25 for q in candidate):continue
            try:plan_manual_tracks(poses,stems,obstacles,planes,candidate)
            except ValueError:continue
            suggestion=[dict(q['placement'],uid=p['uid']) for q,p in zip(candidate,placements)]
            return {'ok':False,'error':str(exc),'suggested_placements':suggestion,'suggestion_message':'整组前移 %+.1f m、左移 %+.1f m 可通过整段检查'%(dx,dy)}
        return {'ok':False,'error':str(exc)}
    return {'ok':True,'frames':len(stems),'targets':len(plans),'message':'整段轨迹预检通过'}


def timeline(raw, placements):
    import math
    from label_gate import load_frame_labels
    from lidar_depth_core import ground_z
    from smooth_track import plan_manual_tracks, ego_speed_profile
    root,frames,stems,poses,obstacles,planes,specs=_preview_context(raw,placements)
    plans=plan_manual_tracks(poses,stems,obstacles,planes,specs,strict=False)
    origin=np.asarray(poses[stems[0]],float);inv=np.linalg.inv(origin)
    heading0=math.atan2(origin[1,0],origin[0,0]);events=[];synthetic=[];real={};untracked=0;ambiguous=0;ego=[];transforms=[]
    for i,s in enumerate(stems):
        rel=inv@np.asarray(poses[s],float);transforms.append(np.linalg.inv(rel).tolist())
        ego.append([float(rel[0,3]),float(rel[1,3]),math.degrees(math.atan2(rel[1,0],rel[0,0]))])
    for i,(plan,spec,p) in enumerate(zip(plans,specs,placements)):
        points=[];blocked=set(plan['precheck']['bad_stems'])
        if plan['precheck']['total']<max(3,len(stems)*.2):events.append({'frame':0,'type':'insufficient_visible_frames','targets':[i],'blocking':True})
        for fi,s in enumerate(stems):
            local=plan['lidar'][s];z=plan['ground_z'][s];world=inv@np.asarray(poses[s],float)@np.array([local['x'],local['y'],z,1.])
            yaw=plan['track']['positions'][s][2]+math.pi-heading0
            points.append([float(world[0]),float(world[1]),math.degrees(yaw),float(world[2])])
            detail=plan['precheck'].get('details',{}).get(s)
            if detail:
                detail=dict(detail);relative=inv@np.asarray(poses[s],float)
                detail['points_world']=[(relative@np.r_[q,1.])[:3].tolist() for q in detail.get('points_lidar',[])]
                if detail.get('centroid_lidar') is not None:detail['position_world']=(relative@np.r_[detail['centroid_lidar'],1.])[:3].tolist()
                events.append({'frame':fi,'type':'real_cloud_collision' if s in blocked else 'clearance_warning','targets':[i],'blocking':s in blocked,'detail':detail})
            if local['x']<2 or local['x']>200 or abs(local['y'])>25:events.append({'frame':fi,'type':'out_of_range','targets':[i],'blocking':False})
        for c in plan['pair_conflicts']:events.append({'frame':stems.index(c['stem']),'type':'synthetic_collision','targets':[c['other'],i],'blocking':True})
        track=plan['track']
        route_mode = ('world_static' if track.get('motion') == 'static'
                      else 'road_follow' if track.get('route_reference') == 'road'
                      else 'custom_world' if track['placement'].get('route') else 'straight_world')
        synthetic.append({'id':i,'uid':p['uid'],'size':spec['lwh'],'class':spec['class'],'points':points,'rotations':[plan['rotations_world'][s] for s in stems],'ground_support':plan['ground_support'],'route_mode':route_mode,'route_diagnostics':track.get('route_diagnostics')})
    vehicle_kinds={'car','suv','van','pickup','truck','bus','motorcycle','bicycle','rider','tricycle','vehicle'}
    for fi,((image,xml),s) in enumerate(zip(frames,stems)):
        data=load_frame_labels(root,xml_path=xml) or {};seen=set();rel=inv@np.asarray(poses[s],float)
        for oi,o in enumerate(data.get('objects',[])):
            if o.get('delete') or (str(o.get('kind') or '').lower() not in vehicle_kinds and str(o.get('parent') or '').lower()!='vehicle'):continue
            try:
                size=[float(o[k]) for k in ('L','W','H')];xyz=np.array([float(o[k]) for k in ('Wx','Wy','Wz')]);yaw=float(o.get('yaw') or 0)
                if min(size)<=.05 or not np.isfinite(size+xyz.tolist()+[yaw]).all():continue
            except (KeyError,TypeError,ValueError):continue
            tid=str(o.get('tracking_id') if o.get('tracking_id') is not None else '').strip()
            if not tid or tid in ('-1','None'):
                untracked+=1;tid='untracked_%d_%d'%(fi,oi)
            key=str(o.get('parent') or 'vehicle')+':'+tid
            if key in seen:ambiguous+=1;continue
            seen.add(key)
            v=rel@np.r_[xyz,1.];yaw_world=yaw+math.atan2(rel[1,0],rel[0,0])
            if key not in real:real[key]={'id':key,'class':o.get('kind') or 'vehicle','size':size,'points':[None]*len(stems)}
            real[key]['points'][fi]=[float(v[0]),float(v[1]),math.degrees(yaw_world),float(v[2]-size[2]/2)]
    from obj_clip_telemetry import track_speeds
    for track in synthetic:track['speed_mps']=track_speeds(stems,track['points'])
    for track in real.values():track['speed_mps']=track_speeds(stems,track['points'],window=5)
    warnings=[]
    for plan in plans:
        warning=(plan['track'].get('route_diagnostics') or {}).get('warning')
        if warning:warnings.append(warning)
    for i,t in enumerate(synthetic):
        if t['ground_support']['supported_frames']<len(stems):warnings.append('目标%d有%d帧近邻地面点不足，使用时序地面估计'%(i+1,len(stems)-t['ground_support']['supported_frames']))
    for i,plan in enumerate(plans):
        far=sum(plan['lidar'][s]['x']>80 for s in stems)
        if far:warnings.append('目标%d有%d帧超过80米，远距点云和地面可能稀疏，需人工验收'%(i+1,far))
    heading_delta=ego[-1][2]-ego[0][2]
    if abs(heading_delta)>.5 and any(t['route_mode']=='straight_world' for t in synthetic):warnings.append('自车航向变化%.2f°；固定世界直线不会自动沿车道转弯，可使用推荐路线或分别编辑路径'%heading_delta)
    if not real:warnings.append('此片段没有可用的真实车辆3D标注，无法展示真实车轨迹；点云碰撞检查仍生效')
    if untracked:warnings.append('%d个真实标注缺少跟踪ID，仅按单帧显示，不连接轨迹'%untracked)
    if ambiguous:warnings.append('%d个同帧重复跟踪ID已跳过'%ambiguous)
    return {'ok':True,'stems':stems,'times':[float(s)-float(stems[0]) for s in stems], 'synthetic':synthetic,'resolved_placements':[p['track']['placement'] for p in plans],'real':list(real.values()),'ego':ego,'ego_speed_mps':ego_speed_profile(poses,stems).tolist(),'ego_speed_source':'lidar_odometry','clip':os.path.basename(root),'camera':os.path.basename(os.path.dirname(frames[0][0])),'world_to_frame':transforms,'events':events,'blocked':any(e['blocking'] for e in events),'warnings':warnings,'world_frame':'first_lidar','real_source':'original_3d_labels'}


def recommend(raw, placements):
    """Repair the submitted routes locally, without replacing their intent."""
    from smooth_track import plan_manual_tracks
    from route_repair import repair
    root,frames,stems,poses,obstacles,planes,specs=_preview_context(raw,placements)
    def evaluate(group):
        return plan_manual_tracks(poses,stems,obstacles,planes,[dict(spec,placement=p) for spec,p in zip(specs,group)],strict=False)
    result=repair(placements,evaluate)
    if result['placements'] is None:return {'ok':True,'suggestions':[],'message':result['message'],'frames':len(stems),'trials':result['trials']}
    plans=result['plans'];changes=result['changes'];support=min(p['ground_support']['supported_frames']/len(stems) for p in plans)
    title='；'.join('目标%d：前移%+.1fm、左移%+.1fm'%(c['target']+1,c['dx'],c['dy']) for c in changes)
    suggestion={'placements':result['placements'],'title':title,'changes':changes,
                'message':'保留各对象原路线形状、方向和速度；%d帧车体点云/素材间碰撞检查通过，最低地面支持率%.0f%%。不替代真实车道/交通规则检查。'%(len(stems),support*100),
                'ground_support_ratio':support,'clearance_warning_frames':sum(len(p['precheck'].get('details',{})) for p in plans)}
    return {'ok':True,'suggestions':[suggestion],'frames':len(stems),'trials':result['trials']}


def road_route(raw, placements):
    from manual_route import road_aligned_route
    from obj_asset_motion import asset_motion_group
    root,frames,stems,poses,obstacles,planes,specs=_preview_context(raw,placements)
    if any(asset_motion_group(spec['class']) == 'static' for spec in specs):
        raise ValueError('静态障碍物固定在世界坐标，不能生成行驶路线')
    routes=[];diagnostics=[]
    for p in placements:
        route,quality=road_aligned_route(poses,stems,p);routes.append(route);diagnostics.append(quality)
    return {'ok':True,'placements':routes,'diagnostics':diagnostics,'message':'已按自车实测行驶方向生成可编辑路线；超出已观测路段为方向外推，不等同车道地图，请预览并检查碰撞。'}
