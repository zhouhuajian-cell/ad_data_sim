#!/usr/bin/env python3
"""片段级平滑轨迹 + 地面时序平滑（修复帧间跳变）。

核心思路：
  ① 世界系轨迹：复演自车 KISS-ICP 轨迹前移 12~20m，
     天然落在可行驶路面上（不会开上地摊/货架）
  ② 片段级一次预检 + 锁死：整条 50 帧用 LiDAR 非地面点云校验，
     通过即锁死，中途绝不重采样
  ③ 地面高度时序平滑：Savitzky-Golay / 滑动平均，消除上下抖动
"""
import math
import os
import sys

import numpy as np


# ============================================================
# ③ 地面高度时序平滑
# ============================================================
def smooth_ground_z(z_list, window=11, poly=2):
    """对逐帧地面高度做时序平滑，消除 RANSAC 抖动。

    Args:
        z_list: 每帧的地面高度（None 表示该帧拟合失败）
    Returns:
        平滑后的列表（None 位置用相邻值填充）
    """
    n = len(z_list)
    if n == 0:
        return []
    arr = np.array([v if v is not None and np.isfinite(v) else np.nan
                    for v in z_list], dtype=float)
    # 先线性插值补空
    idx = np.arange(n)
    good = np.isfinite(arr)
    if good.sum() == 0:
        return [0.0] * n
    if good.sum() == 1:
        return [float(arr[good][0])] * n
    arr = np.interp(idx, idx[good], arr[good])

    # 滑动平均（窗口不超过序列长度）
    w = max(3, min(int(window), n if n % 2 else n - 1))
    if w % 2 == 0:
        w -= 1
    if w < 3:
        return arr.tolist()

    # Savitzky-Golay（无 scipy 时退化为滑动平均）
    try:
        from scipy.signal import savgol_filter
        p = min(int(poly), w - 1)
        return savgol_filter(arr, w, p).tolist()
    except Exception:
        kernel = np.ones(w) / w
        pad = w // 2
        padded = np.pad(arr, pad, mode="edge")
        return np.convolve(padded, kernel, mode="valid").tolist()


# ============================================================
# ① 世界系平滑轨迹（复演自车轨迹前移）
# ============================================================
def build_ego_forward_track(poses, stems, offset_m=15.0,
                            lateral_m=0.0, speed_offset=0.0):
    """复演自车 KISS-ICP 轨迹，向前偏移 offset_m 米。

    这样生成的轨迹天然在自车走过的路面上，绝不会开上人行道/地摊。

    Args:
        poses: stem -> 4x4 位姿（第一帧世界系，LiDAR 系）
        stems: 帧序列
        offset_m: 沿自车前进方向的前移距离
        lateral_m: 横向偏移（车道选择）
        speed_offset: 相对自车的速度差（m/s），正=更快（会慢慢远离）
    Returns:
        track: dict(track_id, positions={stem: (x,y,z_world)})
    """
    # 自车世界系位置序列
    ego = []
    for s in stems:
        T = np.asarray(poses[s], float)
        ego.append(T[:3, 3])       # LiDAR 在世界系的位置
    ego = np.array(ego)

    # YAW-STABLE-FIX: 用全局主方向，避免相邻帧重合时 atan2 翻转
    n = len(stems)
    yaws = np.zeros(n)
    # 全局主方向：首尾位移
    d_main = ego[-1] - ego[0]
    if np.linalg.norm(d_main) < 0.5:
        # 自车几乎没动，用累积位移最大的方向
        initial = np.asarray(poses[stems[0]],float)[:3,0]
        d_main = np.array([initial[0], initial[1], 0.0])
        best = 0.5
        for i in range(n):
            for j in range(i + 1, n):
                dd = ego[j] - ego[i]
                nrm = np.linalg.norm(dd)
                if nrm > best:
                    best = nrm
                    d_main = dd
    yaw_main = math.atan2(d_main[1], d_main[0])

    # 每帧用窗口差分（前后各 5 帧），再退化到主方向
    win = 5
    for i in range(n):
        a = max(0, i - win)
        b = min(n - 1, i + win)
        d = ego[b] - ego[a]
        if np.linalg.norm(d[:2]) > 0.5:
            yaws[i] = math.atan2(d[1], d[0])
        else:
            yaws[i] = yaw_main

    # 角度解缠 + 平滑，消除残余抖动
    for i in range(1, n):
        while yaws[i] - yaws[i - 1] > math.pi:
            yaws[i] -= 2 * math.pi
        while yaws[i] - yaws[i - 1] < -math.pi:
            yaws[i] += 2 * math.pi
    if n >= 5:
        k = np.ones(5) / 5.0
        yaws = np.convolve(np.pad(yaws, 2, mode="edge"), k, mode="valid")

    # WORLD-ABS-FIX: 首帧定绝对世界坐标，之后按固定速度直线前进
    #   （不再"贴着自车"，避免永远和前方真车重叠）
    yaw0 = yaws[0]
    fx, fy = math.cos(yaw0), math.sin(yaw0)
    lx, ly = -math.sin(yaw0), math.cos(yaw0)
    # 首帧位置：自车位置 + 前移 offset_m + 横向 lateral_m
    px0 = ego[0][0] + fx * offset_m + lx * lateral_m
    py0 = ego[0][1] + fy * offset_m + ly * lateral_m
    # FIXED-SPEED: 虚拟车匀速直线（不跟自车变速）
    #   默认 8 m/s (29 km/h)；relative_speed_mps 若给出则用它
    if speed_offset is not None and abs(speed_offset) > 0.01:
        v_virt = abs(float(speed_offset))
    else:
        v_virt = 8.0

    positions = {}
    for i, s in enumerate(stems):
        t = i * 0.1                            # 秒
        px = px0 + fx * (v_virt * t)
        py = py0 + fy * (v_virt * t)
        positions[s] = (float(px), float(py), yaw0)

    return {"track_id": "ego_fwd_%.1f" % offset_m,
            "positions": positions,
            "offset_m": offset_m,
            "lateral_m": lateral_m,
            "speed_offset": speed_offset,
            "world_frame": "first_lidar"}


def build_ego_path_track(poses, stems, offset_m=18., lateral_m=0., relative_speed_mps=1.0, motion='straight', direction='same'):
    """World-space road-following preview using KISS poses; not a lane map.

    For near-stationary ego motion, use the first sensor forward axis rather
    than the direction of centimetre-scale positional noise. For moving ego,
    interpolate along its travelled path and extrapolate at the ends. Offsets
    and speeds are set once for the whole clip, never randomly per frame.
    """
    if not stems:raise ValueError('empty pose sequence')
    mats=[np.asarray(poses[s],float) for s in stems]
    if any(t.shape!=(4,4) or not np.isfinite(t).all() for t in mats):raise ValueError('invalid ego poses')
    xyz=np.array([t[:3,3] for t in mats]); times=np.array([float(s) for s in stems]);dt=times-times[0]
    if np.any(np.diff(times)<=0):raise ValueError('timestamps must increase')
    dist=np.linalg.norm(np.diff(xyz[:,:2],axis=0),axis=1);arc=np.r_[0.,np.cumsum(dist)]
    spread=float(np.max(np.linalg.norm(xyz[:,:2]-xyz[0,:2],axis=1)))
    initial_yaw=math.atan2(mats[0][1,0],mats[0][0,0]);f0=np.array([math.cos(initial_yaw),math.sin(initial_yaw)])
    stationary=spread<0.5
    if not stationary:
        # Only trust a path with enough measurable translation; remove duplicate s.
        keep=np.r_[True,np.diff(arc)>.025]; ss=arc[keep];pts=xyz[keep,:2]
        if len(ss)<3:stationary=True
    def point_at(q):
        if stationary:
            return xyz[0,:2]+f0*q,f0
        def base(z):return np.array([np.interp(z,ss,pts[:,k]) for k in range(2)])
        z=max(0.,min(float(q),float(ss[-1])));pos=base(z)
        d=base(min(ss[-1],z+3.))-base(max(0.,z-3.)); norm=np.linalg.norm(d)
        tangent=d/norm if norm>.2 else f0
        # A near-stationary or reversing segment cannot define a safe forward road.
        if np.dot(tangent,f0)<-.25 and q<3.: tangent=f0
        if q>ss[-1]:pos=pos+tangent*(q-ss[-1])
        return pos,tangent
    positions={};v=float(relative_speed_mps)
    if not np.isfinite(v) or abs(v)>15:raise ValueError('unreasonable relative speed')
    for i,stem in enumerate(stems):
        progress=0. if stationary else float(arc[i]);q=max(2.,progress+float(offset_m)+v*float(dt[i]))
        center,tangent=point_at(q);normal=np.array([-tangent[1],tangent[0]])
        xy=center+normal*float(lateral_m);yaw=math.atan2(tangent[1],tangent[0])
        positions[stem]=(float(xy[0]),float(xy[1]),float(yaw))
    if motion not in ('straight','turn','right','cross_lr','cross_rl'):raise ValueError('invalid object motion')
    if direction not in ('same','oncoming'):raise ValueError('invalid travel direction')
    if motion in ('cross_lr','cross_rl'):
        # Fixed world-space transverse path, anchored in the first LiDAR frame.
        # The road and collision gates remain mandatory; this is not a lane map.
        sign = -1. if motion == 'cross_lr' else 1.
        origin = xyz[0,:2] + f0 * float(offset_m)
        normal = np.array([-f0[1], f0[0]])
        duration = float(dt[-1])
        if duration < 1.0:
            raise ValueError('片段太短，无法生成可信横穿轨迹')
        start = -sign * 5.0
        speed = 10.0 / duration
        yaw = math.atan2(sign * normal[1], sign * normal[0])
        for i,stem in enumerate(stems):
            xy = origin + normal * (start + sign * speed * float(dt[i]))
            positions[stem] = (float(xy[0]),float(xy[1]),yaw)
    if motion in ('turn','right') or (direction=='oncoming' and motion not in ('cross_lr','cross_rl')):
        origin=np.asarray(positions[stems[0]][:2],float);heading=float(positions[stems[0]][2])
        if direction=='oncoming':heading+=math.pi
        forward=np.array([math.cos(heading),math.sin(heading)]);left=np.array([-forward[1],forward[0]])
        measured=0. if stationary else float(arc[-1]/max(dt[-1],.1))
        speed=float(np.clip(measured+v,3.,18.));omega=math.radians(6.)*(1. if motion=='turn' else -1.) if motion!='straight' else 0.
        for i,stem in enumerate(stems):
            angle=omega*float(dt[i]);forward_dist=speed*math.sin(angle)/omega if omega else speed*float(dt[i])
            lateral_dist=speed*(1.-math.cos(angle))/omega if omega else 0.
            xy=origin+forward*forward_dist+left*lateral_dist
            positions[stem]=(float(xy[0]),float(xy[1]),heading+angle)
    return {'track_id':'ego_path_%.1f_%+.1f'%(offset_m,lateral_m),'positions':positions,
            'offset_m':offset_m,'lateral_m':lateral_m,'relative_speed_mps':v,'motion':motion,'direction':direction,
            'trajectory_kind':'ego_path_approx','stationary_ego':stationary,'world_frame':'first_lidar'}

def world_to_lidar(track, poses, stems):
    """世界系轨迹 -> 各帧 LiDAR 系坐标。"""
    out = {}
    for s in stems:
        T = np.asarray(poses[s], float)
        px, py, pyaw = track["positions"][s]
        # 世界 -> 当前 LiDAR
        P = np.array([px, py, 0.0])
        R = T[:3, :3]
        t = T[:3, 3]
        local = R.T @ (P - t)
        # yaw 转局部
        local_yaw = pyaw - math.atan2(R[1, 0], R[0, 0])
        out[s] = {"x": float(local[0]), "y": float(local[1]),
                  "yaw_rad": float(local_yaw)}
    return out


# ============================================================
# ② 片段级预检（整条轨迹一次校验，通过即锁死）
# ============================================================
def precheck_track(track_lidar, stems, obst_by_stem,
                   planes_by_stem, lwh,
                   max_collision_ratio=0.20,
                   max_pts=15,
                   expand_long=1.0, expand_lat=0.6,
                   x_min=2.0, x_max=80.0, y_max=10.0, ground_by_stem=None):
    """整条轨迹的片段级预检。

    Returns: dict(ok, collision_frames, total, ratio, reason)
    """
    from cloud_collision import check_placement_cloud

    n_coll = 0
    total = 0
    bad = []
    details = {}
    for s in stems:
        d = track_lidar.get(s)
        if d is None:
            continue
        x, y = d["x"], d["y"]
        # 视野范围
        if x < x_min or x > x_max or abs(y) > y_max:
            continue
        total += 1
        plane = planes_by_stem.get(s)
        virt = {"x": x, "y": y, "z": 0.0,
                "yaw": math.degrees(d["yaw_rad"]),
                "size": list(lwh)}
        if ground_by_stem is not None:virt["ground_z"]=ground_by_stem[s]
        ok, info = check_placement_cloud(
            obst_by_stem.get(s, np.zeros((0, 3), np.float32)),
            virt, plane, expand_long=expand_long,
            expand_lat=expand_lat, max_pts=max_pts)
        if info.get('severity')!='clear':details[s]=info
        if not ok:
            n_coll += 1
            bad.append(s)

    ratio = (n_coll / total) if total else 1.0
    ok = (total >= max(3, len(stems) * 0.2)) and \
        (ratio <= max_collision_ratio)
    return {"ok": ok, "collision_frames": n_coll,
            "total": total, "ratio": round(ratio, 3),
            "bad_stems": bad,"details":details,
            "reason": "ok" if ok else
                      "碰撞率 %.0f%% > %.0f%%" % (ratio * 100,
                                                  max_collision_ratio * 100)}


def lock_track(track, stems):
    """锁死轨迹：返回不可变的逐帧位姿表。"""
    return {s: dict(track["positions"][s]) for s in stems}


# ============================================================
# 便捷入口
# ============================================================
def plan_smooth_track(poses, stems, obst_by_stem, planes_by_stem,
                      lwh, offset_candidates=(12, 15, 18, 21),
                      lateral_candidates=(0.0, -3.5, 3.5),
                      max_collision_ratio=0.20, max_pts=15,
                      world_speed_mps=8.0, trajectory_kind='straight', relative_speed_mps=1.0):
    """一次性规划并锁死整条轨迹（不逐帧重采样）。

    Returns: dict(track, lock, precheck) or None
    """
    best = None
    for off in offset_candidates:
        for lat in lateral_candidates:
            if trajectory_kind=='follow_road':
                trk = build_ego_path_track(poses, stems, offset_m=off, lateral_m=lat,
                                           relative_speed_mps=relative_speed_mps)
            else:
                trk = build_ego_forward_track(poses, stems, offset_m=off, lateral_m=lat,
                                              speed_offset=world_speed_mps)
            lid = world_to_lidar(trk, poses, stems)
            chk = precheck_track(lid, stems, obst_by_stem,
                                 planes_by_stem, lwh,
                                 max_collision_ratio=max_collision_ratio,
                                 max_pts=max_pts)
            # PLAN-RANK-FIX: 优先通过 + 碰撞率最低 + offset 适中（12~18）
            _off_pen = abs(off - 15.0)
            rank = (1 if chk["ok"] else 0,
                    -chk["ratio"],
                    chk["total"],
                    -abs(lat),
                    -_off_pen)
            if best is None or rank > best[0]:
                best = (rank, trk, lid, chk)
    if best is None:
        return None
    return {"track": best[1], "lidar": best[2], "precheck": best[3]}


def plan_multiple_tracks(poses, stems, obst_by_stem, planes_by_stem, asset_specs,
                         offset_candidates=(12.,18.,25.,32.,40.,50.,60.),
                         lateral_candidates=(0.,-3.5,3.5,-7.,7.), relative_speed_mps=1.,
                         image_pair_clear=None, visible_y_max=8.0):
    """Plan distinct targets over the clip; reject point-cloud and pairwise overlaps.

    Pairwise circumscribed circles are conservative for arbitrary yaw. This is
    a preview gate, not proof that unobserved real space is empty.
    """
    from obj_asset_motion import asset_motion_group
    accepted=[]
    for index,spec in enumerate(asset_specs):
        fixed = asset_motion_group(spec.get('class')) == 'static'
        size=np.asarray(spec['lwh'],float)
        if size.shape!=(3,) or np.any(~np.isfinite(size)) or np.any(size<=0):raise ValueError('invalid asset dimensions')
        best=None
        for off in offset_candidates:
            for lat in ((0.,) if not fixed and spec.get('motion') in ('cross_lr','cross_rl') else lateral_candidates):
                # Keep targets in separate lateral corridors; 3D-safe vehicles
                # placed one behind the other may otherwise collapse into one
                # confusing image-space overlap. This is only a preliminary gate.
                if any(abs(lat-p['track']['lateral_m'])<3.0 for p in accepted):continue
                if fixed:
                    first = np.asarray(poses[stems[0]], float)
                    center = first @ [off, lat, 0., 1.]
                    yaw = math.atan2(first[1,0], first[0,0]) - math.pi
                    tr = {'positions': dict.fromkeys(stems, (float(center[0]), float(center[1]), yaw)),
                          'offset_m': off, 'lateral_m': lat, 'motion': 'static',
                          'direction': 'same', 'trajectory_kind': 'world_static'}
                else:
                    if spec.get('direction')=='oncoming' and abs(lat)<3.:continue
                    tr=build_ego_path_track(poses,stems,offset_m=off,lateral_m=lat,relative_speed_mps=relative_speed_mps,motion=spec.get('motion','straight'),direction=spec.get('direction','same'))
                tr['track_id']='synthetic_%d_%s'%(index,str(spec['uid']))
                local=world_to_lidar(tr,poses,stems)
                check=precheck_track(local,stems,obst_by_stem,planes_by_stem,size,max_collision_ratio=0.,y_max=visible_y_max)
                if not check['ok'] or check['total'] < max(3, math.ceil(len(stems)*0.8)):continue
                collision=False
                radius=.5*float(np.hypot(size[0],size[1]))
                for prev in accepted:
                    other=prev['size'];minimum=radius+.5*float(np.hypot(other[0],other[1]))+.5
                    for stem in stems:
                        a=tr['positions'][stem];b=prev['track']['positions'][stem]
                        if np.hypot(a[0]-b[0],a[1]-b[1])<minimum:
                            collision=True;break
                    if collision:break
                if collision:continue
                if image_pair_clear is not None and not image_pair_clear(local,size,accepted):continue
                rank=(check['total'],-abs(lat),-abs(off-(18.+index*10.)))
                if best is None or rank>best[0]:best=(rank,{'track':tr,'lidar':local,'precheck':check,'size':size.tolist()})
        if best is None:raise ValueError('无法为素材 %s 规划无冲突的连续轨迹'%spec['uid'])
        accepted.append(best[1])
    return accepted


def oriented_boxes_overlap(a, size_a, b, size_b, margin=.15):
    """Separating-axis test; a circumscribed circle rejects valid adjacent lanes."""
    ca,sa=math.cos(a[2]),math.sin(a[2]);cb,sb=math.cos(b[2]),math.sin(b[2])
    axes_a=np.array([[ca,sa],[-sa,ca]]);axes_b=np.array([[cb,sb],[-sb,cb]])
    delta=np.array(b[:2])-np.array(a[:2])
    ha=np.array(size_a[:2],float)/2+margin/2;hb=np.array(size_b[:2],float)/2+margin/2
    for axis in np.vstack([axes_a,axes_b]):
        reach_a=float(np.abs(axes_a@axis)@ha);reach_b=float(np.abs(axes_b@axis)@hb)
        if abs(float(delta@axis))>=reach_a+reach_b:return False
    return True


def ego_speed_profile(poses,stems):
    """Planar LiDAR odometry speed; shared by preview and relative-speed motion."""
    if not stems:return np.empty(0)
    if len(stems)==1:return np.array([0.])
    times=np.asarray([float(s) for s in stems]);intervals=np.diff(times)
    if np.any(intervals<=0):raise ValueError('帧时间必须递增')
    xy=np.asarray([np.asarray(poses[s],float)[:2,3] for s in stems])
    segment=np.linalg.norm(np.diff(xy,axis=0),axis=1)/intervals
    if not np.isfinite(segment).all():raise ValueError('自车位姿包含无效数值')
    speed=np.clip(np.r_[segment[0],segment],0.,55.)
    return np.clip(np.asarray(smooth_ground_z(speed.tolist(),window=9,poly=2)),0.,55.)


def plan_manual_tracks(poses, stems, obstacles, planes, specs, strict=True):
    """Absolute user placement in first LiDAR coordinates, then world motion."""
    from obj_asset_motion import asset_motion_group, stationary_placement
    if not stems: raise ValueError('没有帧')
    first = np.asarray(poses[stems[0]], float)
    times = np.array([float(s) for s in stems]); dt=times-times[0]
    if np.any(np.diff(times)<=0):raise ValueError('帧时间必须递增')
    heading = math.atan2(first[1,0],first[0,0])
    intervals=np.diff(times)
    ego_speed=ego_speed_profile(poses,stems)
    accepted=[]
    for i,spec in enumerate(specs):
        fixed = asset_motion_group(spec.get('class')) == 'static'
        p=stationary_placement(spec['placement']) if fixed else dict(spec['placement'])
        reference=p.get('route_reference') or ('world' if p.get('route') or abs(float(p.get('yaw',0.)))>1. else 'road')
        if reference not in ('road','world'):raise ValueError('路线参考系无效')
        route_diagnostics={'source':'user_world_route' if p.get('route') else 'fixed_world_heading'}
        if reference=='road':
            from manual_route import road_aligned_route
            observed=np.array([np.asarray(poses[s],float)[:2,3] for s in stems])
            if len(stems)>=3 and np.sum(np.linalg.norm(np.diff(observed,axis=0),axis=1))>=5.:
                p,route_diagnostics=road_aligned_route(poses,stems,p)
            else:
                # Do not invent a road direction in stationary/very short clips.
                p.pop('route',None)
                route_diagnostics={'source':'first_frame_heading_fallback','warning':'自车有效位移不足5米，未推断道路方向；沿首帧指定方向行驶'}
        yaw=math.radians(float(p['yaw'])); speed=float(p['speed'])
        origin=first @ np.array([float(p['x']),float(p['y']),0.,1.])
        direction=first[:3,:3] @ np.array([math.cos(yaw),math.sin(yaw),0.])
        mode=p.get('speed_mode','absolute')
        if mode not in ('relative','absolute'):raise ValueError('速度模式无效')
        velocity=np.clip(ego_speed+speed,0.,55.) if mode=='relative' else np.full(len(stems),speed)
        distance=np.r_[0.,np.cumsum((velocity[1:]+velocity[:-1])*.5*intervals)]
        from manual_route import sample_route
        route=sample_route(p,distance)
        # Renderer adds 180 degrees to its track convention.
        positions={s:(float(origin[0]+direction[0]*travel),float(origin[1]+direction[1]*travel),heading+yaw-math.pi) for s,travel in zip(stems,distance)}
        if route is not None:
            xy,angles=route;positions={}
            for s,q,a in zip(stems,xy,angles):
                v=first@np.array([q[0],q[1],0.,1.]);forward=first[:3,:3]@np.array([math.cos(a),math.sin(a),0.])
                positions[s]=(float(v[0]),float(v[1]),math.atan2(forward[1],forward[0])-math.pi)
        track={'positions':positions,'lateral_m':p['y'],'offset_m':p['x'],
               'motion':'static' if fixed else 'manual_world','trajectory_kind':'manual_world','world_frame':'first_lidar','placement':dict(p),
               'route_reference':reference,'route_diagnostics':route_diagnostics}
        local=world_to_lidar(track,poses,stems)
        ground,ground_info=manual_ground_heights(poses,stems,local,planes,return_diagnostics=True,world_positions=positions)
        from obj_ground_pose import ground_rotation
        world_rotations={s:ground_rotation(positions[s][2]+math.pi-heading,ground_info['normals_world'][s]) for s in stems}
        rotations_lidar={s:(np.asarray(poses[s])[:3,:3].T@first[:3,:3]@world_rotations[s]).tolist() for s in stems}
        check=precheck_track(local,stems,obstacles,planes,spec['lwh'],max_collision_ratio=0.,y_max=25.,ground_by_stem=ground,x_max=200.)
        if strict and not check['ok']:raise ValueError('目标 %d：真实场景碰撞 %d/%d 帧，可评估 %d/%d 帧；首个冲突 %s。请调整位置或速度'%(i+1,check['collision_frames'],check['total'],check['total'],len(stems),','.join(check['bad_stems'][:3]) or '无'))
        pair_conflicts=[]
        for prior_index,prev in enumerate(accepted):
            conflicts=[s for s in stems if oriented_boxes_overlap(positions[s],spec['lwh'],prev['track']['positions'][s],prev['size'])]
            pair_conflicts.extend({'stem':s,'other':prior_index} for s in conflicts)
            conflict=conflicts[0] if conflicts else None
            if strict and conflict is not None:
                raise ValueError('目标 %d 与目标 %d 在第 %d 帧发生车体重叠，请调整方向、位置或速度（时刻 %s）'%(i+1,prior_index+1,stems.index(conflict)+1,conflict))
        accepted.append({'track':track,'lidar':local,'precheck':check,'size':spec['lwh'],'pair_conflicts':pair_conflicts,'ground_z':ground,'ground_support':ground_info,'rotations_lidar':rotations_lidar,'rotations_world':{s:r.tolist() for s,r in world_rotations.items()}})
    return accepted


def manual_ground_heights(poses,stems,local,planes,return_diagnostics=False,world_positions=None):
    """Smooth height in a fixed world frame, never smooth camera-relative Z."""
    from lidar_depth_core import ground_z
    inv=np.linalg.inv(np.asarray(poses[stems[0]],float));transforms=[];raw=[];support=[];normals=[]
    chunks=planes.get('_world_ground_chunks') or [];cloud=np.concatenate(chunks) if chunks else np.empty((0,3))
    tree=None
    if len(cloud):
        from scipy.spatial import cKDTree
        tree=cKDTree(cloud[:,:2])
    for s in stems:
        m=inv@np.asarray(poses[s],float);p=local[s];z=ground_z(planes[s],p['x'],p['y'])
        world=m@np.array([p['x'],p['y'],z,1.]);height=float(world[2]);count=0
        normal=m[:3,:3]@np.asarray(planes[s]['normal'],float)
        if normal[2]<0:normal=-normal
        if world_positions is not None:
            wp=inv@np.r_[world_positions[s][:2],0.,1.];world[:2]=wp[:2]
        if tree is not None:
            ids=tree.query_ball_point(world[:2],7.)
            q=cloud[ids];q=q[np.abs(q[:,1]-world[1])<3.] if len(q) else q
            if len(q)>=40 and np.ptp(q[:,0])>3 and np.ptp(q[:,1])>.8:
                # Fit in centered coordinates, reject high obstacles and outliers.
                v=q[:,:2]-world[:2];a=np.c_[v,np.ones(len(v))];keep=np.ones(len(q),bool)
                for _ in range(4):
                    if keep.sum()<30:break
                    coef=np.linalg.lstsq(a[keep],q[keep,2],rcond=None)[0];res=q[:,2]-a@coef
                    median=np.median(res[keep]);mad=np.median(abs(res[keep]-median));keep=abs(res-median)<max(.04,3*1.4826*mad)
                if keep.sum()>=30 and np.hypot(*coef[:2])<.15 and abs(coef[2]-height)<.5:
                    height=float(coef[2]);count=int(keep.sum());normal=np.array([-coef[0],-coef[1],1.])
        support.append(count);transforms.append(m);raw.append(height);normals.append(normal/np.linalg.norm(normal))
    if any(support) and not all(support):
        good=np.flatnonzero(support);times=np.array([float(s) for s in stems]);supported=np.array(raw)[good]
        # Hold the nearest validated surface beyond measured coverage. Do not
        # invent a far slope from per-frame near-road RANSAC fits.
        filled=np.interp(times,times[good],supported)
        raw=[raw[i] if support[i] else float(filled[i]) for i in range(len(raw))]
    # Surface orientation is smoothed in the same fixed frame as height.
    # Never average camera-relative normals: that would suppress real ego pitch.
    normals=np.asarray(normals);times=np.array([float(s) for s in stems])
    if any(support):
        good=np.flatnonzero(support)
        normals=np.column_stack([np.interp(times,times[good],normals[good,k]) for k in range(3)])
    normals=np.column_stack([smooth_ground_z([np.median(normals[max(0,i-2):i+3,k]) for i in range(len(stems))],window=11,poly=2) for k in range(3)])
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    local_normals={s:(m[:3,:3].T@n).tolist() for s,m,n in zip(stems,transforms,normals)}
    # Median removes isolated RANSAC errors; SG retains the road grade.
    med=[float(np.median(raw[max(0,i-2):min(len(raw),i+3)])) for i in range(len(raw))]
    z_world=smooth_ground_z(med,window=11,poly=2);out={}
    for s,m,z in zip(stems,transforms,z_world):
        p=local[s]
        if abs(m[2,2])<.5:raise ValueError('自车姿态异常，无法稳定接地')
        if world_positions is None:
            out[s]=float((z-m[2,0]*p['x']-m[2,1]*p['y']-m[2,3])/m[2,2])
        else:
            wp=inv@np.r_[world_positions[s][:2],0.,1.];wp[2]=z;lp=np.linalg.inv(m)@wp
            p['x']=float(lp[0]);p['y']=float(lp[1]);out[s]=float(lp[2])
    if return_diagnostics:return out,{'supported_frames':sum(n>0 for n in support),'total':len(stems),'world_z_max_step_m':float(np.max(abs(np.diff(z_world)))) if len(z_world)>1 else 0.,'normals_lidar':local_normals,'normals_world':{s:n.tolist() for s,n in zip(stems,normals)}}
    return out


def collect_world_road(xyz,plane,relative_pose):
    """Conservative near-road observations, aligned across the full clip."""
    n=np.asarray(plane['normal']);res=np.abs(xyz@n+plane['offset'])
    q=xyz[(xyz[:,0]>3)&(xyz[:,0]<45)&(np.abs(xyz[:,1])<12)&(res<.22)]
    if len(q)>3000:q=q[np.linspace(0,len(q)-1,3000).astype(int)]
    return (np.asarray(relative_pose)@np.c_[q,np.ones(len(q))].T).T[:,:3]
