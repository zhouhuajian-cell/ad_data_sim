"""World-frame speed estimates and compact, evidence-based preview hints."""
import math,os
import numpy as np

def track_speeds(stems,points,window=1):
    times=np.asarray([float(s) for s in stems]);result=[None]*len(stems)
    if len(stems)<2:return result
    typical=float(np.median(np.diff(times)));limit=max(.3,typical*2.5)
    steps=[None]*(len(stems)-1)
    for i in range(len(steps)):
        if points[i] is None or points[i+1] is None:continue
        a,b=np.asarray(points[i][:2],float),np.asarray(points[i+1][:2],float);dt=times[i+1]-times[i]
        if dt<=0 or dt>limit or not np.isfinite(np.r_[a,b]).all():continue
        v=float(np.linalg.norm(b-a)/dt)
        if v<=80:steps[i]=v
    for i in range(len(result)):
        values=[steps[j] for j in (i-1,i) if 0<=j<len(steps) and steps[j] is not None]
        if points[i] is not None and values:
            left,right=i,i
            radius=max(1,int(window)//2)
            while left>max(0,i-radius) and steps[left-1] is not None:left-=1
            while right<min(len(stems)-1,i+radius) and steps[right] is not None:right+=1
            t=times[left:right+1];xy=np.asarray([p[:2] for p in points[left:right+1]],float);dt=t-t.mean()
            velocity=dt@xy/float(dt@dt)
            result[i]=float(np.linalg.norm(velocity))
    return result

def real_speed_profiles(poses,stems,labels):
    origin=np.linalg.inv(np.asarray(poses[stems[0]],float));tracks={}
    for i,s in enumerate(stems):
        seen=set();T=origin@np.asarray(poses[s],float)
        for o in labels.get(s,[]):
            if o.get('delete'):continue
            tid=o.get('tracking_id');tid='' if tid is None else str(tid)
            if not tid or tid in ('-1','None'):continue
            key=(str(o.get('parent') or ''),tid)
            if key in seen:
                if key in tracks:tracks[key][i]=None
                continue
            seen.add(key)
            try:p=T@np.array([float(o[k]) for k in ('Wx','Wy','Wz')]+[1.])
            except (ValueError,KeyError,TypeError):continue
            if not np.isfinite(p).all():continue
            tracks.setdefault(key,[None]*len(stems))[i]=p[:2].tolist()
    return {k:track_speeds(stems,p,window=5) for k,p in tracks.items()}

def frame_tips(objects,ego_speed):
    tips=[];synthetic=[o for o in objects if o.get('source')=='synthetic'];real=[o for o in objects if o.get('source')=='real']
    if not any(o.get('in_front',True) for o in synthetic):tips.append('本帧无可见仿真目标，请检查视野或遮挡。')
    near=[]
    for o in real:
        box=o.get('box3d') or {}
        if 0<float(box.get('x') or 0)<12 and abs(float(box.get('y') or 0))<4:near.append(float(box['x']))
    if near and ego_speed is not None and ego_speed>15:tips.append('前方真实目标约%.1fm，重点检查遮挡边界。'%min(near))
    for o in synthetic:
        box=o.get('box3d') or {};v=o.get('speed_mps');yaw=math.radians(float(box.get('yaw_deg') or 0))
        if ego_speed is not None and v is not None and ego_speed-v>3 and 2<float(box.get('x') or 0)<80 and abs(float(box.get('y') or 0))<3.5 and math.cos(yaw)>.8:
            tips.append('同向仿真目标低于自车%.1fkm/h，注意整段可见时长。'%((ego_speed-v)*3.6));break
    if real and any(o.get('speed_mps') is None for o in real):tips.append('部分真实目标缺少连续轨迹，速度显示为—。')
    if not real:tips.append('本帧无可用真实目标标注。')
    return tips[:2]

def frame_info(clip,camera,stems,index,ego_speed,objects,speed_source="lidar_odometry"):
    return {'clip':str(clip),'camera':str(camera),'frame_index':index+1,'frame_count':len(stems),'timestamp':str(stems[index]),'time_s':float(stems[index])-float(stems[0]),'ego_speed_mps':None if ego_speed is None else float(ego_speed),'speed_source':speed_source,'tips':frame_tips(objects,None if ego_speed is None else float(ego_speed))}
