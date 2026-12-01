"""User routes in first LiDAR coordinates; rounded corners and metric arc length."""
import numpy as np


def validate_route(placement):
    route=placement.get('route')
    if route is None or route==[]:return None
    if not isinstance(route,list) or not 2<=len(route)<=32:raise ValueError('路线需要2至32个路径点')
    a=np.asarray(route,dtype=float)
    if a.shape!=(len(route),2) or not np.isfinite(a).all():raise ValueError('路线坐标无效')
    if np.any((a[:,0]<-80)|(a[:,0]>500)|(np.abs(a[:,1])>80)):raise ValueError('路线超出编辑范围：前方-80至500米，左右80米')
    if np.linalg.norm(a[0]-[placement['x'],placement['y']])>.05:raise ValueError('路线起点必须与目标摆放位置一致')
    if np.any(np.linalg.norm(np.diff(a,axis=0),axis=1)<.25):raise ValueError('相邻路径点至少间隔0.25米')
    return a


def sample_route(placement,distance):
    points=validate_route(placement)
    if points is None:return None
    samples=[points[0]]
    def line(end):
        start=samples[-1];n=max(1,int(np.ceil(np.linalg.norm(end-start)/.15)))
        samples.extend(start+(end-start)*t for t in np.linspace(0,1,n+1)[1:])
    for i in range(1,len(points)-1):
        prev,corner,nxt=points[i-1:i+2];v1=corner-prev;v2=nxt-corner
        radius=.2*min(np.linalg.norm(v1),np.linalg.norm(v2))
        entry=corner-v1/np.linalg.norm(v1)*radius;exit=corner+v2/np.linalg.norm(v2)*radius
        line(entry);n=max(8,int(np.ceil(2*radius/.15)))
        samples.extend((1-t)**2*entry+2*(1-t)*t*corner+t*t*exit for t in np.linspace(0,1,n+1)[1:])
    line(points[-1]);curve=np.asarray(samples);keep=np.r_[True,np.linalg.norm(np.diff(curve,axis=0),axis=1)>1e-7];curve=curve[keep]
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]
    travel=np.clip(distance,0,arc[-1]);x=np.interp(travel,arc,curve[:,0]);y=np.interp(travel,arc,curve[:,1])
    dx=np.gradient(curve[:,0],arc);dy=np.gradient(curve[:,1],arc);angles=np.unwrap(np.arctan2(dy,dx))
    return np.column_stack([x,y]),np.interp(travel,arc,angles)


def road_aligned_route(poses, stems, placement):
    """Editable reference from measured ego path; extrapolation is explicit."""
    import copy, math
    first=np.asarray(poses[stems[0]],float);inv=np.linalg.inv(first)
    path=np.array([(inv@np.asarray(poses[s],float))[:2,3] for s in stems])
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    keep=np.r_[True,np.diff(arc)>.03];path=path[keep];arc=arc[keep]
    if len(path)<3 or arc[-1]<5:raise ValueError('自车有效行驶轨迹不足5米，无法可靠推断道路直行方向，请手动编辑路线')
    def point(q):
        a=float(np.clip(q,0,arc[-1]));pos=np.array([np.interp(a,arc,path[:,k]) for k in range(2)])
        lo=max(0,a-4);hi=min(arc[-1],a+4);tangent=np.array([np.interp(hi,arc,path[:,k])-np.interp(lo,arc,path[:,k]) for k in range(2)]);n=np.linalg.norm(tangent)
        if n<.1:raise ValueError('自车轨迹方向不可靠，请手动编辑路线')
        tangent/=n
        if q>arc[-1]:pos+=tangent*(q-arc[-1])
        return pos,tangent
    p=copy.deepcopy(placement)
    from smooth_track import ego_speed_profile
    times=np.asarray([float(s) for s in stems]);dt=np.diff(times)
    speed=float(p.get('speed',0.))
    velocity=np.clip(ego_speed_profile(poses,stems)+speed,0.,55.) if p.get('speed_mode','absolute')=='relative' else np.full(len(stems),speed)
    travel=float(np.sum((velocity[1:]+velocity[:-1])*.5*dt))
    length=min(max(30.,travel+10.),498.-float(p['x']))
    offsets=np.linspace(0,length,25);route=[]
    for d in offsets:
        pos,t=point(float(p['x'])+d);pos+=np.array([-t[1],t[0]])*float(p['y']);route.append(pos)
    route=np.array(route);route+=np.array([p['x'],p['y']])-route[0];p['route']=route.tolist();p['route'][0]=[float(p['x']),float(p['y'])]
    p['route_reference']='road'
    tangent=route[1]-route[0];p['yaw']=math.degrees(math.atan2(tangent[1],tangent[0]))
    if np.any((route[:,0]<-80)|(route[:,0]>500)|(abs(route[:,1])>80)):raise ValueError('道路方向路线超出编辑范围，请缩短前距')
    return p,{'source':'measured_ego_path_approximation','observed_path_m':float(arc[-1]),'extrapolated_m':max(0.,float(p['x'])+length-float(arc[-1]))}
