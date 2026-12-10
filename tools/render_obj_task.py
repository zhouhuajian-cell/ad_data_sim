#!/usr/bin/env python3
"""按参数渲染 OBJ 合成图（前端实时调参用）。

参数：
  count      物体数量
  cls        类别
  dist_min   最近距离 m
  dist_max   最远距离 m
  lat        横向范围 ±m
  scale      尺寸倍率
  shadow     阴影强度
  occlusion  遮挡裁剪
  light      auto/day/night
"""
import argparse
import glob
import json
import os
import math
import sys

import cv2
import numpy as np

sys.path.insert(0, "/opt/ue5_synth/tools")
from asset_lib import OBJ_ROOT, pick, refresh
from obj_render_fixes import (crop_sprite_by_alpha, solidify_alpha,
                             contact_shadow)
from data_source import list_clips
from label_gate import list_clip_frames, load_frame_labels
from real_calib import body_to_pixel_real

REAL_ASSETS = "/data/obj_assets_real"
# PATCH-SPRITE: Blender 渲染的 GLB 贴片库（按类别 + yaw 角度）
PATCH_ROOT = "/data/assets_global/OBJ_PATCH"

try:
    from ground_masks import foreground_mask, hood_mask, road_mask
    HAS_MASKS = True
except ImportError:
    HAS_MASKS = False


def _pick_patch(cls, prefer_yaw_deg=180.0):
    """PATCH-SPRITE: 从 OBJ_PATCH 按 yaw 选最接近的贴片。"""
    d = os.path.join(PATCH_ROOT, cls)
    if not os.path.isdir(d):
        return None, None
    fs = sorted(glob.glob(os.path.join(d, "*_yaw*.png")))
    if not fs:
        return None, None
    best = None
    best_d = 1e9
    for f in fs:
        b = os.path.basename(f)
        try:
            yaw = int(b.split("_yaw")[1].split(".")[0])
        except Exception:
            continue
        # 环形角差
        diff = abs((yaw - prefer_yaw_deg + 180) % 360 - 180)
        if diff < best_d:
            best_d = diff
            best = f
    if best is None:
        return None, None
    im = cv2.imread(best, cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.shape[2] != 4:
        return None, None
    return im, {"size_m": _real_patch_size(cls),
                "source": "blender_patch",
                "file": os.path.basename(best),
                "yaw": int(os.path.basename(best).split("_yaw")[1].split(".")[0])}


def _real_patch_size(cls):
    """OBJ_PATCH 的真实尺寸（米），与 batch_kenney_render.py 的 CLASS_SPEC 一致。"""
    return {
        "car":   {"width": 1.80, "height": 1.50, "length": 4.50},
        "suv":   {"width": 1.90, "height": 1.75, "length": 4.70},
        "van":   {"width": 1.95, "height": 2.10, "length": 5.20},
        "truck": {"width": 2.30, "height": 2.90, "length": 7.00},
        "cone":  {"width": 0.40, "height": 0.70, "length": 0.40},
        # PATCH-SIZE-ALL: 补齐 bus/bicycle/motorcycle/barrier
        "bus":      {"width": 2.50, "height": 3.20, "length": 11.0},
        "bicycle":  {"width": 0.60, "height": 1.20, "length": 1.80},
        "motorcycle": {"width": 0.80, "height": 1.30, "length": 2.20},
        "barrier":  {"width": 0.50, "height": 0.90, "length": 2.00},
    }.get(cls, {"width": 1.80, "height": 1.50, "length": 4.50})


_GOOD_CACHE = {}


def _load_good_list():
    """GOOD-LIST: 加载质检合格的抠图清单（按类别分组）。"""
    global _GOOD_CACHE
    if _GOOD_CACHE:
        return _GOOD_CACHE
    # DISABLE-OLD-CUTOUT: 老抠图已废弃，改用 canonical 3D
    fp = "/opt/ue5_synth/tools/__disabled__rear_cutouts.json"
    out = {}
    if os.path.isfile(fp):
        try:
            import json as _j
            raw = _j.load(open(fp, encoding="utf-8"))
            # REAR-STRUCT-FIX: rear_cutouts.json 是 {cls: [item...]}
            if isinstance(raw, dict):
                for _c, _items in raw.items():
                    out[_c] = [it["path"] for it in _items
                               if isinstance(it, dict) and it.get("path")]
            else:
                for it in raw:
                    out.setdefault(it["cls"], []).append(it["path"])
        except Exception as e:
            print("WARN good_cutouts 加载失败:", e)
            out = {}
    _GOOD_CACHE = out
    return out


CANON_INDEX = "/data/assets_global/OBJ_3D/asset_index_obj3d.json"
_CANON_CACHE = {}


def _load_canon_index():
    """CANON-3D-FIRST: 加载规范化 3D 资产索引。"""
    global _CANON_CACHE
    if _CANON_CACHE:
        return _CANON_CACHE
    out = {}
    if os.path.isfile(CANON_INDEX):
        try:
            import json as _j
            d = _j.load(open(CANON_INDEX, encoding="utf-8"))
            for a in (d.get("assets") or []):
                c = a.get("true_class") or "car"
                out.setdefault(c, []).append(a)
        except Exception:
            out = {}
    _CANON_CACHE = out
    return out


def _pick_canonical(cls, asset_id=None):
    """返回 (None, meta) 表示走 3D 路径；这里只做标记。"""
    idx = _load_canon_index()
    lst = idx.get(cls) or []
    if asset_id:
        lst = [a for a in lst if a.get('uid') == asset_id]
        if not lst:
            raise ValueError('指定素材不存在或与类别不匹配: %s' % asset_id)
    if not lst:
        return None
    import hashlib as _hl
    import random as _rnd
    _seed = int.from_bytes(_hl.sha256(str(cls).encode("utf-8")).digest()[:8],
                           "little")
    a = lst[_rnd.Random(_seed).randrange(len(lst))]
    sz = a.get("lwh") or [4.6, 1.9, 1.4]
    # 返回特殊标记，调用方据此走 Blender 3D
    return ({"_canon3d": True, "path": a.get("path"),
             "uid": a.get("uid"), "lwh": sz,
             "size_m": {"length": sz[0], "width": sz[1],
                        "height": sz[2]}},
            {"size_m": {"length": sz[0], "width": sz[1],
                        "height": sz[2]},
             "source": "canon3d", "file": a.get("uid"),
             "path": a.get("path")})


def find_sprite(cls, light, scale=1.0, yaw_deg=180.0, prefer=None, asset_id=None):
    """REAL-FIRST: 真实抠图优先（质量最好），Blender 贴片兜底。

    prefer:
        'real'  -> 强制用真实抠图
        'patch' -> 强制用 Blender 贴片
        None    -> 真实抠图优先，没有再退贴片
    """
    # CANON-3D-FIRST: 优先 canonical 3D 模型
    _canon = _pick_canonical(cls, asset_id=asset_id)
    if _canon is not None:
        return _canon

    if prefer != "patch":
        # GOOD-LIST: 只从质检合格的抠图里选（剔除碎片）
        _good = _load_good_list().get(cls) or []
        if _good:
            import random as _rnd
            _pickf = _good[_rnd.Random(hash(cls) & 0xFFFF).randrange(
                len(_good))]
            _im = cv2.imread(_pickf, cv2.IMREAD_UNCHANGED)
            if _im is not None and _im.ndim == 3 and _im.shape[2] == 4:
                return _im, {"size_m": _real_size(cls),
                             "source": "real_cutout",
                             "file": os.path.basename(_pickf)}

    # Blender 贴片
    im, meta = _pick_patch(cls, prefer_yaw_deg=yaw_deg)
    if im is not None:
        return im, meta

    # 真实素材（旧路径兜底）
    if os.path.isdir(os.path.join(REAL_ASSETS, cls)):
        fs = sorted(glob.glob(os.path.join(REAL_ASSETS, cls, "*.png")))
        if fs:
            im = cv2.imread(fs[0], cv2.IMREAD_UNCHANGED)
            if im is not None and im.ndim == 3 and im.shape[2] == 4:
                return im, {"size_m": _real_size(cls), "source": "real_extract"}

    path, meta = pick(cls, "front", light, OBJ_ROOT)
    if path and os.path.isfile(path):
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if im is not None and im.ndim == 3 and im.shape[2] == 4:
            return im, meta
    return None, None


def _real_size(cls):
    """真实素材的默认尺寸（米）。"""
    return {
        "car": {"width": 1.80, "height": 1.50, "length": 4.30},
        "suv": {"width": 1.90, "height": 1.75, "length": 4.50},
        "truck": {"width": 2.00, "height": 2.30, "length": 5.20},
        "van": {"width": 2.00, "height": 2.20, "length": 5.00},
        "pedestrian": {"width": 0.55, "height": 1.70, "length": 0.50},
        "rider": {"width": 0.70, "height": 1.75, "length": 1.00},
        "three": {"width": 1.30, "height": 1.60, "length": 1.80},
    }.get(cls, {"width": 1.0, "height": 1.5, "length": 2.0})


def project_quad(cam, x, y, l_m, h_m, w_m=None):
    """QUAD-3D-FIX: 用真实 3D 点投影四边形，保证轮胎精确贴地。

    参数:
        x, y    目标中心（body 坐标，米；x 纵向，y 横向）
        l_m     车长（沿 x 轴）
        h_m     车高
        w_m     车宽（沿 y 轴；两轮车用窄值，四轮车可传）

    返回 4 点 [(lt),(rt),(rb),(lb)]，依次为左上/右上/右下/左下。
        - 底边两点：地面 z=0 上 (x ± l/2, y)
        - 顶边两点：地面 z=h 上 (x ± l/2, y)
    这样无论透视如何，底边都严格落在地面，车顶按真实高度。
    """
    half = l_m / 2.0
    # 四个 3D 点（左下、右下用地面 z=0；左上、右上用 z=h）
    pts = [
        [x - half, y, 0.0],    # 0 地面-左
        [x + half, y, 0.0],    # 1 地面-右
        [x - half, y, h_m],    # 2 顶-左
        [x + half, y, h_m],    # 3 顶-右
    ]
    uv, z, ok = body_to_pixel_real(cam, pts)
    if not ok.all() or not np.isfinite(uv).all():
        return None
    # 顺序：左上、右上、右下、左下
    return np.array([uv[2], uv[3], uv[1], uv[0]], np.float32)


def _run_canonical_branch(cfg, pp, frames, out, sp, cls,
                          dmin, dmax, lat, scl, asset_specs=None):
    """CANON-BRANCH: 用 Blender 渲染 canonical 3D 模型。"""
    import subprocess
    import tempfile
    BL = "/data/blender-4.2.23-linux-x64/blender"
    RP = "/opt/ue5_synth/tools/render_canonical_task_gpu.py"
    _checker = None
    _extractor = None
    Kn_ = Rr = tv_ = None

    lwh = sp.get("lwh") or [4.6, 1.9, 1.4]
    from obj_harmonize import ForegroundHarmonizer
    harmonizer = ForegroundHarmonizer() if pp.get('harmonize', True) else None
    asset_specs=asset_specs or [{'sprite':sp,'class':cls}]
    count=len(asset_specs)
    os.makedirs(out, exist_ok=True)

    # 每个 GLB 的最低网格不一定是轮胎底，资产级标定优先于类别默认值。
    asset_ground = {}
    ground_cfg = "/opt/ue5_synth/config/obj_asset_ground_offsets.json"
    try:
        with open(ground_cfg, encoding="utf-8") as f:
            asset_ground = (json.load(f).get("by_asset_uid") or {})
    except Exception as e:
        print("  接地偏移配置不可用:", str(e)[:80])

    # CLIP-TRACK: 整段共享同一世界轨迹，禁止逐帧重新随机落点。
    from obj_clip_trajectory import (compute_kiss_poses,
                                     compute_xml_ego_poses, plan_tracks_3d,
                                     pose_at, stable_seed)
    from obj_scene_lighting import estimate_lighting, resolve_lighting
    estimated_lighting = estimate_lighting(cv2.imread(frames[0][0]))
    lighting_request = dict(pp.get('lighting') or {})
    requested_mode = lighting_request.get('mode', estimated_lighting['mode'])
    default_profile = 'soft_day' if requested_mode == 'day' else 'legacy'
    if pp.get('fusion_profile', default_profile) == 'soft_day':
        preset = dict(mode='day', version='v2', sun_energy=.28, sun_angle=30., contact_energy=0.)
        preset.update(lighting_request)
        lighting_request = preset
        pp = dict(pp)
        pp.setdefault('daylight_post', True)
        pp.setdefault('wheel_motion', True)
        pp.setdefault('soft_glass', True)
    clip_lighting = resolve_lighting(estimated_lighting,
                                     lighting_request, bool(pp.get('hdri_enabled')))
    from obj_daylight_post import postprocess, visible_body_alpha, audit_alpha_coverage
    daylight_post_enabled = bool(pp.get('daylight_post', False)) and clip_lighting['version']=='v2' and clip_lighting['mode']=='day'
    from obj_adaptive_appearance import estimate_profile, apply_profile
    appearance = {'enabled': False, 'reason': 'existing_profile', 'samples': 0}
    if daylight_post_enabled and pp.get('adaptive_appearance', True) is True:
        indices = np.unique(np.linspace(0, len(frames)-1, min(7, len(frames)), dtype=int))
        appearance = estimate_profile(cv2.imread(frames[i][0]) for i in indices)
    pp = dict(pp, adaptive_appearance=appearance['enabled'])
    print('OBJ appearance:', appearance, flush=True)
    print('  光照模式:',clip_lighting['mode'],'来源:首帧统计，整段固定',flush=True)
    stems = [os.path.splitext(os.path.basename(p))[0] for p, _ in frames]
    clip_root = os.path.realpath(os.path.dirname(os.path.dirname(frames[0][0])))
    cache_key = "%016x" % stable_seed(clip_root, *stems)
    cache_path = os.path.join("/data/avsynth/cache/ego_motion",
                              cache_key + ".json")
    try:
        from obj_scene_motion import compute_obj_poses, visual_cache_path
        ego_poses, trajectory_mode = compute_obj_poses(
            clip_root, stems, cache_path=cache_path)
        if trajectory_mode.endswith('_visual_tilt'):cache_path=visual_cache_path(cache_path)
    except Exception as e:
        if pp.get('require_lidar_motion'):
            raise ValueError('该clip雷达自车轨迹计算失败，不能使用固定相对轨迹替代：'+str(e)) from e
        print("  KISS 轨迹不可用，改用 XML EgoPose SE2:", str(e)[:100])
        try:
            ego_poses = compute_xml_ego_poses(clip_root, stems)
            trajectory_mode = "xml_ego_se2"
        except Exception as e2:
            print("  XML 轨迹也不可用，退回固定相对位置（不跳变）:",
                  str(e2)[:100])
            ego_poses = {s: np.eye(4) for s in stems}
            trajectory_mode = "fixed_relative_fallback"
    relative_speed = float(pp.get("relative_speed_mps", -1.0))
    # 先读完整片段真实 3D 框，再全局搜索连续轨迹；禁止仅看首帧。
    labels_by_stem = {}
    for (frame_path, xml_name), s in zip(frames, stems):
        try:
            d = load_frame_labels(clip_root, xml_path=xml_name)
            labels_by_stem[s] = list((d or {}).get("objects") or [])
        except Exception:
            labels_by_stem[s] = []
    # SMOOTH-TRACK-INTEGRATE: 片段级平滑轨迹（复演自车轨迹 + 预检 + 锁死）
    from smooth_track import (plan_smooth_track, smooth_ground_z,
                              build_ego_forward_track, world_to_lidar, ego_speed_profile)
    from lidar_depth_core import load_points as _lp2
    from lidar_depth_core import fit_ground_plane as _fg2
    from cloud_collision import extract_obstacle_points as _eop2

    # TURN-RIGHT-MODE: turn=左转(+9°/s) / right=右转(-9°/s)
    _tmode = pp.get("trajectory_mode")
    # "Straight" means road-aligned travel in the UI, not a fixed global ray.
    # Explicit hand-drawn world routes keep their original geometry.
    if _tmode == 'straight' and pp.get('straight_reference', 'road') == 'road':
        _tmode = 'follow_road'
    if _tmode in ("turn", "right"):
        import smooth_track as _smooth, math as _math
        _straight = _smooth.build_ego_forward_track
        # 左转 omega>0，右转 omega<0
        _omega_sign = 1.0 if _tmode == "turn" else -1.0
        _omega_rate = _omega_sign * _math.radians(9.0)
        def _turning(poses, stems, offset_m=15.0, lateral_m=0.0,
                     speed_offset=0.0):
            track = _straight(poses, stems, offset_m, lateral_m,
                              speed_offset)
            if not stems:
                return track
            x0, y0, yaw0 = track["positions"][stems[0]]
            speed = abs(float(speed_offset or 8.0))
            omega = _omega_rate
            t0 = float(stems[0])
            for stem in stems:
                dt = max(0.0, float(stem) - t0)
                yaw = yaw0 + omega * dt
                track["positions"][stem] = (
                    x0 + speed / omega * (_math.sin(yaw) - _math.sin(yaw0)),
                    y0 + speed / omega * (_math.cos(yaw0) - _math.cos(yaw)),
                    yaw)
            track["trajectory_kind"] = (
                "world_arc_left" if _omega_sign > 0 else "world_arc_right")
            return track
        _smooth.build_ego_forward_track = _turning

    # 预加载 50 帧障碍点云 + 地面高度
    _obst_by_stem, _planes_by_stem, _z_raw = {}, {}, []
    for _s in stems:
        _bp = os.path.join(clip_root, "lidar_hs_pandar128_topmiddle",
                           _s + ".bin")
        if not os.path.isfile(_bp):
            _obst_by_stem[_s] = np.zeros((0, 3), np.float32)
            _planes_by_stem[_s] = None
            _z_raw.append(None)
            continue
        try:
            _xyz = _lp2(_bp)[:, :3]
            _pl = _fg2(_xyz)
            _planes_by_stem[_s] = _pl
            if _tmode=='manual_world' and _pl and _pl.get('sane'):
                from smooth_track import collect_world_road
                _planes_by_stem.setdefault('_world_ground_chunks',[]).append(collect_world_road(_xyz,_pl,np.linalg.inv(np.asarray(ego_poses[stems[0]]))@np.asarray(ego_poses[_s])))
            _obst_by_stem[_s] = (_eop2(_xyz, _pl) if _pl
                                 else np.zeros((0, 3), np.float32))
            _z_raw.append(_pl["ground_z_at_15m"]
                          if _pl and _pl.get("sane") else None)
        except Exception:
            _obst_by_stem[_s] = np.zeros((0, 3), np.float32)
            _planes_by_stem[_s] = None
            _z_raw.append(None)

    if _tmode in ('cross_lr', 'cross_rl'):
        missing = [s for s in stems if not os.path.isfile(os.path.join(
            clip_root, "lidar_hs_pandar128_topmiddle", s + ".bin")) or not _planes_by_stem.get(s)]
        if missing:
            raise ValueError('横穿轨迹需要完整点云及有效地面拟合，缺失 %d 帧' % len(missing))

    # 地面高度时序平滑（消除上下抖动）
    _z_smooth = smooth_ground_z(_z_raw, window=11, poly=2)
    _gz_by_stem = {s: _z_smooth[i] for i, s in enumerate(stems)}
    if _z_raw:
        _vals = [v for v in _z_raw if v is not None]
        if _vals:
            print("  地面 Z: 原始波动 %.3f -> 平滑后 %.3f" % (
                max(_vals) - min(_vals),
                max(_z_smooth) - min(_z_smooth)))

    # Every requested asset gets its own clip-level track and unique ID.
    from obj_asset_motion import asset_motion_group
    contains_static = any(asset_motion_group(spec['class']) == 'static' for spec in asset_specs)
    if _tmode == 'manual_world':
        from smooth_track import plan_manual_tracks
        if any(not _planes_by_stem.get(s) for s in stems):raise ValueError('人工摆放需要完整片段点云与地面拟合')
        plans=plan_manual_tracks(ego_poses,stems,_obst_by_stem,_planes_by_stem,[{'lwh':q['sprite']['lwh'],'class':q['class'],'placement':q['placement']} for q in asset_specs])
    elif contains_static or count>1 or _tmode in ('random','cross_lr','cross_rl'):
        if count>1 and _tmode not in ('follow_road','random'):raise ValueError('multi-object tasks require random or follow_road')
        from smooth_track import plan_multiple_tracks
        _pair_clear=None
        if count>1 and _tmode=='random':
            from PIL import Image as _PILImage
            from obj_track_projection import projected_bbox,too_much_overlap
            from lidar_depth_core import ground_z as _ground_at
            _cam_by_stem={};_size_by_stem={}
            for _img,_xml in frames:
                _stem=os.path.splitext(os.path.basename(_img))[0]
                if not _xml:raise ValueError('多目标轨迹预检缺少同帧标定: '+_stem)
                _labels=load_frame_labels(clip_root,xml_path=_xml)
                if not _labels or not _labels.get('camera'):raise ValueError('多目标轨迹预检无法读取标定: '+_stem)
                _cam_by_stem[_stem]=_labels['camera']
                with _PILImage.open(_img) as _im:
                    _size_by_stem[_stem]=(_im.height,_im.width)
            def _plan_bbox(_track,_size,_stem):
                _local=_track.get(_stem);_plane=_planes_by_stem.get(_stem)
                if _local is None:return None
                _gz=_gz_by_stem.get(_stem)
                if _plane:
                    _target=_ground_at(_plane,_local['x'],_local['y'])
                    _gz=_target if _gz is None else _gz+_target-_ground_at(_plane,15.,0.)
                if _gz is None:_gz=0.
                return projected_bbox(_local,_size,_cam_by_stem[_stem],_size_by_stem[_stem],_gz)
            def _pair_clear(_local,_size,_accepted):
                for _prior in _accepted:
                    for _stem in stems:
                        if too_much_overlap(_plan_bbox(_local,_size,_stem),
                                            _plan_bbox(_prior['lidar'],_prior['size'],_stem),.12):
                            return False
                return True
        _planning_specs=[{'uid':q['sprite']['uid'],'class':q['class'],'lwh':q['sprite'].get('lwh') or [4.6,1.9,1.4],'motion':q.get('motion','straight'),'direction':q.get('direction','same')} for q in asset_specs]
        plans=plan_multiple_tracks(ego_poses,stems,_obst_by_stem,_planes_by_stem,_planning_specs,
                                  relative_speed_mps=float(pp.get('relative_speed_mps',1.0)),image_pair_clear=_pair_clear,
                                  visible_y_max=max(lat+2.0,8.0))
    else:
        _plan=plan_smooth_track(
            ego_poses, stems, _obst_by_stem, _planes_by_stem, lwh,
            offset_candidates=((12,18,25,30) if _tmode=='follow_road' else (25,)),
            lateral_candidates=tuple(float(v) for v in pp.get('lateral_candidates',(0.,-3.5,3.5))),
            max_collision_ratio=(0.0 if _tmode=='follow_road' else float(pp.get('max_collision_ratio',0.20))),
            world_speed_mps=float(pp.get('world_speed_mps',8.0)),
            trajectory_kind=('follow_road' if _tmode=='follow_road' else 'straight'),
            relative_speed_mps=float(pp.get('relative_speed_mps',1.0)))
        if not _plan:raise ValueError('未找到可用的片段级轨迹')
        plans=[_plan]
    for idx,plan in enumerate(plans):
        plan['track']['track_id']='synthetic_%d_%s'%(idx,asset_specs[idx]['sprite']['uid'])
        print('  轨迹 %s 预检 %s 碰撞 %d/%d'%(plan['track']['track_id'],
              '通过' if plan['precheck']['ok'] else '未通过',
              plan['precheck']['collision_frames'],plan['precheck']['total']))
    from obj_clip_telemetry import real_speed_profiles, frame_info, track_speeds
    _real_speeds=real_speed_profiles(ego_poses,stems,labels_by_stem)
    _synthetic_speeds={p['track']['track_id']:track_speeds(stems,[p['track']['positions'][s][:2] for s in stems]) for p in plans}
    _ego_speeds=ego_speed_profile(ego_poses,stems)
    _speed_source='lidar_odometry' if trajectory_mode.startswith('kiss') else 'xml_pose_estimate' if trajectory_mode=='xml_ego_se2' else 'unavailable'
    if _speed_source=='unavailable':_ego_speeds=[None]*len(stems)
    _camera_name=os.path.basename(os.path.dirname(frames[0][0]))
    tracks=[]
    trajectory_records=[]

    # 稳定种子不依赖 Python 进程的 hash 随机化。
    import random as _rnd
    rng = _rnd.Random(stable_seed(clip_root, cls, sp.get("uid")))

    n = 0
    render_config_dir = os.path.join(out, 'render_configs')
    lighting_dir = os.path.join(out, 'lighting')
    os.makedirs(render_config_dir, exist_ok=True)
    os.makedirs(lighting_dir, exist_ok=True)
    previous_lidar_context = None
    preview_first_frame = pp.get('preview_first_frame') is True
    for frame_idx, (img_p, xml_n) in enumerate(frames[:1] if preview_first_frame else frames):
        stem = os.path.splitext(os.path.basename(img_p))[0]
        clip_dir = os.path.dirname(os.path.dirname(img_p))
        # XML-STEM-FIX: 同名 XML 自动补齐（优先 _align 目录）
        if not xml_n:
            import glob as _gx
            for sub in ("label_lidar_hs_pandar128_topmiddle_align/"
                        "cam_st_x2f_front",
                        "label_lidar_hs_pandar128_topmiddle"):
                c = _gx.glob(os.path.join(clip_dir, sub, stem + ".xml"))
                if c:
                    xml_n = c[0]
                    break
        # 每帧必须使用同 stem 的 XML；复用首帧标定/标签会造成时序错配。
        K, T, frame_labels = None, None, None
        try:
            if not xml_n:
                raise ValueError("missing same-stem XML")
            frame_labels = load_frame_labels(clip_dir, xml_path=xml_n)
            cam = frame_labels["camera"]
            Kn = np.asarray(cam["K"], np.float64)
            R = np.asarray(cam["R"], np.float64)
            tv = np.asarray(cam["t"], np.float64)
            raw = cv2.imread(img_p)
            if raw is None:
                raise ValueError("unreadable frame")
            H, W = raw.shape[:2]
            K = {"fx": float(Kn[0, 0]), "fy": float(Kn[1, 1]),
                 "cx": float(Kn[0, 2]), "cy": float(Kn[1, 2]),
                 "W": W, "H": H}
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = tv
            Kn_ = {"fx": K["fx"], "fy": K["fy"],
                   "cx": K["cx"], "cy": K["cy"]}
            Rr, tv_ = R, tv
        except Exception as e:
            print("  [%s] 同帧标定/标签不可用: %s" % (stem, str(e)[:80]))
        if K is None:
            continue

        # Blender 是针孔相机；统一使用保持原 K 的去畸变画面。
        dist = np.asarray(cam.get("distortion") or [], np.float64)
        und_p = os.path.join(out, "_und_%s.png" % stem)
        if dist.size:
            raw = cv2.undistort(raw, Kn, dist, None, Kn)
        if not cv2.imwrite(und_p, raw):
            raise IOError('Unable to write lossless background: ' + stem)

        # 同 stem LiDAR + 当前帧地面，供 3D 碰撞与遮挡共同使用。
        lidar_xyz, plane = None, None
        try:
            from lidar_depth_core import load_points, fit_ground_plane
            lp = os.path.join(clip_dir, "lidar_hs_pandar128_topmiddle",
                              stem + ".bin")
            if os.path.isfile(lp):
                lidar_xyz = load_points(lp)[:, :3]
                plane = fit_ground_plane(lidar_xyz,
                                         seed=stable_seed(stem) & 0xffff)
                if not plane or not plane.get("sane"):
                    plane = None
        except Exception as e:
            print("  [%s] LiDAR/地面不可用: %s" % (stem, str(e)[:80]))

        temporal_lidar_support = previous_lidar_context
        if lidar_xyz is not None:
            previous_lidar_context = (stem, lidar_xyz)
        else:
            previous_lidar_context = None

        # 每帧重算语义掩码；模型对象复用，禁止复用首帧掩码。
        vehicles = []
        try:
            from batch_canonical_v2 import MaskChecker
            _checker = MaskChecker(raw, Kn_, Rr, tv_, extractor=_extractor,
                                   diagnostics=lidar_xyz is not None and plane is not None)
            _extractor = _checker.ext
        except Exception as e:
            print("  [%s] MaskChecker 不可用: %s" % (stem, str(e)[:60]))
            _checker = None

        gate3d = bool(frame_labels and lidar_xyz is not None and plane)
        placed_labels = list(frame_labels.get("objects") or []) if frame_labels else []

        _tries = 0
        for i in range(count):
            sp=asset_specs[i]['sprite'];cls=asset_specs[i]['class']
            lwh=sp.get('lwh') or [4.6,1.9,1.4]
            _plan=plans[i];smooth_lidar=_plan['lidar'];_plan_ok=bool(_plan['precheck']['ok'])
            _tid0=_plan['track']['track_id']
            placed=False
            _sd=smooth_lidar.get(stem)
            existing_track = tracks[i] if i < len(tracks) else None
            max_tries = 1 if (_sd is not None or existing_track is not None) else 0
            local_tries = 0
            fail_reason = "no_candidate"
            footprint_warning = None
            while local_tries < max_tries and not placed:
                local_tries += 1
                _tries += 1
                if _tmode=='random' and (_checker is None or not gate3d):
                    fail_reason = 'missing_road_mask_or_lidar_ground'
                    continue
                if _sd is not None:
                    x = _sd["x"]
                    y = _sd["y"]
                    yaw = math.degrees(_sd["yaw_rad"])
                    if i == 0 and _tries < 3:
                        print("  [XY-DEBUG] stem=%s x=%.2f y=%.2f yaw=%.1f lat=%.1f" % (
                            stem, x, y, yaw, lat))
                    if x < 2.0 or x > (200.0 if _tmode=='manual_world' else 80.0) or abs(y) > (25.0 if _tmode=='manual_world' else max(lat + 2.0, 8.0)):
                        fail_reason = "track_out_of_range"
                        continue
                elif existing_track is not None:
                    x, y, yaw = pose_at(existing_track,
                                        ego_poses[stem], stem)
                    if x < 2.0 or x > (200.0 if _tmode=='manual_world' else 80.0) or abs(y) > (25.0 if _tmode=='manual_world' else max(lat + 2.0, 8.0)):
                        fail_reason = "track_out_of_range"
                        continue
                else:
                    fail_reason = "no_clip_level_track"
                    continue
                yaw = (yaw + 180.0) % 360.0
                # 道路门禁与真实物体门禁分离。3D 数据齐全时允许自然的
                # 2D 重叠；数据缺失时退回保守的像素级拒绝。
                if _checker is not None:
                    okf, foot, why = _checker.footprint_ok(
                        x, y, lwh[0], lwh[1], yaw,
                        reject_vehicle=(_tmode=='random' or not gate3d))
                    from obj_render_policy import footprint_is_blocking
                    if footprint_is_blocking(_tmode,gate3d,_plan_ok,okf,why):
                        fail_reason = why
                        continue
                    if not okf:footprint_warning=why
                if gate3d:
                    from lidar_depth_core import ground_z as _gzp
                    # SMOOTH-GZ: 用时序平滑后的地面高度
                    gz = _plan.get('ground_z',{}).get(stem) if _tmode=='manual_world' else _gz_by_stem.get(stem)
                    if gz is None:
                        gz = _gzp(plane, x, y)
                    elif _tmode!='manual_world':
                        gz += _gzp(plane,x,y) - _gzp(plane,15.0,0.0)
                    # CLOUD-ONLY-GATE: 只用点云盒体判据（片段级预检已保证）
                    #   不再用 XML 标注框 margin=0.25 硬拒（标注本身有误差）
                    if _sd is not None and _plan_ok:
                        pass          # 片段级预检已通过 -> 直接放行
                    else:
                        from cloud_collision import check_placement_cloud
                        _vo = {"x": x, "y": y, "z": 0.0, "yaw": yaw,
                               "size": list(lwh)}
                        _okc, _ic = check_placement_cloud(
                            _obst_by_stem.get(stem,
                                              np.zeros((0, 3), np.float32)),
                            _vo, _planes_by_stem.get(stem),
                            max_pts=15)
                        if not _okc:
                            fail_reason = "cloud_collision"
                            continue
                else:
                    gz = 0.0
                # 许多 GLB 的几何最低点并不是轮胎最低点（保险杠、排气或
                # 隐藏网格会更低）。仅按整车 bbox.min_z 接地会造成轮胎悬空。
                # 预览阶段做小幅接地沉降；物理碰撞框仍以真实地面 gz 为准。
                default_sink = {
                    "car": 0.08, "suv": 0.09, "van": 0.10,
                    "truck": 0.12, "bus": 0.12,
                    "motorcycle": 0.04, "bicycle": 0.03,
                    "cone": 0.01, "barrier": 0.02,
                }.get(cls, 0.06)
                calibrated_sink = (asset_ground.get(str(sp.get("uid"))) or
                                   {}).get("contact_sink_m", default_sink)
                contact_sink = max(0.0, min(
                    float(pp.get("contact_sink_m", calibrated_sink)), 0.20))
                render_z = gz - contact_sink
                _cur_tid = ((existing_track or {}).get("track_id")
                            or _tid0)
                vehicles.append({
                    "uid": sp.get("uid"), "glb": sp.get("path"),
                    "x": round(x, 6), "y": round(y, 6),
                    "z": round(render_z, 6),
                    "ground_z": round(gz, 6),
                    "contact_sink_m": round(contact_sink, 3),
                    "footprint_warning":footprint_warning,
                    "yaw": round(yaw, 6), "size": lwh, "class": cls,
                    "track_id": _cur_tid
                })
                if _tmode=='manual_world':
                    vehicles[-1]['rotation_matrix']=_plan['rotations_lidar'][stem]
                # TRACKID-NONE-FIX: 用 existing_track 或平滑轨迹兜底
                if existing_track is not None:
                    vehicles[-1]["track_id"] = existing_track["track_id"]
                    vehicles[-1]["velocity_xy"] = [
                        round(float(q), 4)
                        for q in existing_track.get("velocity_xy", [0, 0])]
                    vehicles[-1]["motion_model"] = existing_track.get(
                        "motion_model", "ego_fwd")
                    vehicles[-1]["relative_speed_mps"] = existing_track.get(
                        "relative_speed_mps", 0.0)
                else:
                    vehicles[-1]["track_id"] = _tid0
                    _positions = _plan["track"]["positions"] if _plan else {}
                    _i0 = max(0, frame_idx - 1)
                    _i1 = min(len(stems) - 1, frame_idx + 1)
                    _dt = float(stems[_i1]) - float(stems[_i0])
                    if _dt > 0 and stems[_i0] in _positions and stems[_i1] in _positions:
                        _a = _positions[stems[_i0]]
                        _b = _positions[stems[_i1]]
                        vehicles[-1]["velocity_xy"] = [round((_b[k] - _a[k]) / _dt, 4) for k in (0, 1)]
                    else:
                        vehicles[-1]["velocity_xy"] = None
                    vehicles[-1]["motion_model"] = ("ego_path_approx" if _tmode in ("follow_road","random") else "ego_fwd_uniform")
                    vehicles[-1]["motion_kind"] = _plan['track'].get('motion', asset_specs[i].get('motion','straight'))
                    vehicles[-1]["travel_direction"] = _plan['track'].get('direction','same')
                    vehicles[-1]["relative_speed_mps"] = None
                placed_labels.append({
                    "kind": "synthetic_" + cls, "delete": 0,
                    "Wx": x, "Wy": y, "Wz": gz + lwh[2] / 2.0,
                    "L": lwh[0], "W": lwh[1], "H": lwh[2],
                    "yaw": np.deg2rad(yaw),
                    "tracking_id": _cur_tid
                })
                trajectory_records.append({
                    "stem": stem, "track_id": _cur_tid,
                    "x": round(x, 4), "y": round(y, 4),
                    "ground_z": round(gz, 4), "yaw_deg": round(yaw, 4),
                    "rendered": True, "reason": "ok", "footprint_warning":footprint_warning
                })
                placed = True
            if not placed:
                # TRACKS-NONE-FIX: 有平滑轨迹或旧轨迹都算"存在"，不跳过
                if existing_track is not None or _sd is not None:
                    _tid = (existing_track["track_id"]
                            if existing_track is not None
                            else _tid0)
                    trajectory_records.append({
                        "stem": stem, "track_id": _tid,
                        "rendered": False, "reason": fail_reason
                    })
                    print("  [%s] 轨迹目标暂时隐藏: %s" % (stem, fail_reason))
                    continue
                print("  [%s] 没有可用的片段级轨迹（跳过）" % stem)
                break

        ann_dir = os.path.join(out, "annotations")
        os.makedirs(ann_dir, exist_ok=True)
        # 逐目标生成 3D 八角点及投影框；可见框在合成后进一步收紧。
        ann_objects = []
        occ_stat = None
        rd_stat = None
        for v in vehicles:
            L, Wd, Hh = [float(q) for q in v["size"]]
            cx, cy = float(v["x"]), float(v["y"])
            cz = float(v["z"]) + Hh / 2.0
            yr = np.deg2rad(float(v["yaw"]))
            co, si = np.cos(yr), np.sin(yr)
            from obj_ground_pose import box_corners,ground_rotation
            rotation=np.asarray(v.get('rotation_matrix',ground_rotation(yr,[0,0,1.])))
            corners3d=box_corners([cx,cy,float(v['z'])],[L,Wd,Hh],rotation)
            uv, zz, ok = body_to_pixel_real(cam, corners3d)
            valid = ok & np.isfinite(uv).all(axis=1)
            corners2d = [[round(float(a), 2), round(float(b), 2)]
                         for a, b in uv] if valid.all() else []
            if valid.any():
                vv = uv[valid]
                bbox = [max(0.0, float(vv[:, 0].min())),
                        max(0.0, float(vv[:, 1].min())),
                        min(float(K["W"] - 1), float(vv[:, 0].max())),
                        min(float(K["H"] - 1), float(vv[:, 1].max()))]
                bbox = [round(q, 2) for q in bbox]
            else:
                bbox = None
            ann_objects.append({
                "source": "synthetic", "class": v["class"], "asset_id": v["uid"],
                "visibility": "unverified_multi" if len(vehicles)>1 else "pending",
                "footprint_warning":v.get("footprint_warning"),
                "range_quality":"far_requires_review" if cx>80 else "standard",
                "track_id": v["track_id"], "in_front": bool(valid.any()),
                "bbox2d": bbox, "bbox2d_sim": bbox,
                "corners": corners2d,
                "box3d": {"x": cx, "y": cy, "z": float(v["ground_z"]),
                          "yaw_deg": float(v["yaw"]),
                          "rotation_matrix":rotation.tolist(),
                          "render_base_z":float(v['z']),
                          "dimensions_m": [L, Wd, Hh]},
                "speed_mps": _synthetic_speeds.get(v['track_id'],[None]*len(stems))[frame_idx],
                "speed_source": "synthetic_world_trajectory",
                "velocity_mps": v.get("velocity_xy"),
                "velocity_frame": "first_lidar_world_xy",
                "relative_speed_mps": v.get("relative_speed_mps"),
                "motion_model": v.get("motion_model"),
                "motion_kind": v.get("motion_kind"),
                "travel_direction": v.get("travel_direction"),
                "contact_sink_m": float(v["contact_sink_m"]),
            })

        if _tmode=='random' and len(ann_objects)>1:
            for ai, a in enumerate(ann_objects):
                for b in ann_objects[ai+1:]:
                    p,q=a.get('bbox2d'),b.get('bbox2d')
                    if not p or not q: continue
                    overlap=max(0.,min(p[2],q[2])-max(p[0],q[0]))*max(0.,min(p[3],q[3])-max(p[1],q[1]))
                    smaller=min(max(0.,p[2]-p[0])*max(0.,p[3]-p[1]),max(0.,q[2]-q[0])*max(0.,q[3]-q[1]))
                    if smaller and overlap/smaller>0.15:
                        raise ValueError('frame %s synthetic targets overlap excessively in image space'%stem)

        # REAL-BOX-EXPORT: 真实车 3D 框 -> 2D BBox
        try:
            import math as _m2
            _fl = (frame_labels or {}).get("objects") or []
            if stem.endswith(".664") and len(_fl) > 0:
                print("  [REALBOX-DEBUG] frame_labels objects=%d  Rr=%s tv_=%s" % (
                    len(_fl), type(Rr).__name__,
                    None if tv_ is None else np.asarray(tv_).shape))
            for _it in _fl:
                if _it.get("delete"):
                    continue
                try:
                    _L = float(_it.get("L") or 0)
                    _W2 = float(_it.get("W") or 0)
                    _H2 = float(_it.get("H") or 0)
                    _cx = float(_it.get("Wx") or 0)
                    _cy = float(_it.get("Wy") or 0)
                    _cz = float(_it.get("Wz") or 0)
                    _yw = float(_it.get("yaw") or 0)
                    if _L <= 0.1 or _W2 <= 0.1:
                        continue
                    _co, _si = _m2.cos(_yw), _m2.sin(_yw)
                    _rc = []
                    for _dx in (-_L/2, _L/2):
                        for _dy in (-_W2/2, _W2/2):
                            for _dz in (-_H2/2, _H2/2):
                                _rc.append([_cx + _dx*_co - _dy*_si,
                                            _cy + _dx*_si + _dy*_co,
                                            _cz + _dz])
                    # PP-IMPORT-FIX: 手动投影（避免依赖未导入函数）
                    from lidar_depth_core import project_points as _ppj
                    _Km = np.array([[Kn_["fx"], 0, Kn_["cx"]],
                                    [0, Kn_["fy"], Kn_["cy"]],
                                    [0, 0, 1.0]])
                    _uv, _zz, _ok = _ppj(
                        np.array(_rc), _Km, Rr, tv_)
                    _val = _ok & np.isfinite(_uv).all(axis=1)
                    if not _val.any():
                        continue
                    _vv = _uv[_val]
                    _bb = [round(float(max(0.0, _vv[:,0].min())), 2),
                           round(float(max(0.0, _vv[:,1].min())), 2),
                           round(float(min(K["W"]-1, _vv[:,0].max())), 2),
                           round(float(min(K["H"]-1, _vv[:,1].max())), 2)]
                    if _bb[2] - _bb[0] < 2 or _bb[3] - _bb[1] < 2:
                        continue
                    ann_objects.append({
                        "source": "real",
                        "class": str(_it.get("kind") or "vehicle"),
                        "track_id": str(_it.get("tracking_id") or ""),
                        "speed_mps": (_real_speeds.get((str(_it.get('parent') or ''),str(_it.get('tracking_id')))) or [None]*len(stems))[frame_idx],
                        "speed_source": "real_world_label_trajectory_estimate",

                        "in_front": True,
                        "bbox2d": _bb, "bbox2d_sim": _bb,
                        "corners": [[round(float(_uv[j,0]),2),round(float(_uv[j,1]),2)] for j in (0,4,6,2,1,5,7,3)] if _val.all() else [],
                        "box3d": {"x": _cx, "y": _cy, "z": _cz,
                                  "yaw_deg": _m2.degrees(_yw),
                                  "dimensions_m": [_L, _W2, _H2]},
                    })
                except Exception as _e1:
                    if stem.endswith(".664"):
                        print("  [REALBOX-ERR1]", str(_e1)[:100])
                    continue
        except Exception as _e2:
            print("  [REALBOX-ERR2]", str(_e2)[:120])

        alpha_path = os.path.join(out, stem + '_alpha.png')
        if lidar_xyz is not None:
            from obj_bev_diagnostics import write_bev_diagnostics
            try:
                write_bev_diagnostics(out, stem, raw, lidar_xyz, plane, Kn, Rr, tv_, placed_labels,
                                      getattr(_checker, 'diagnostic_surface', None),
                                      getattr(_checker, 'veh', None), vehicles)
            except (OSError, cv2.error) as exc:
                print(f'  [{stem}] OBJ BEV diagnostics could not be saved: {exc}', flush=True)
        if not vehicles:
            if not cv2.imwrite(alpha_path, np.zeros(raw.shape[:2], np.uint8)):
                raise IOError('Unable to write empty alpha: ' + stem)
            # 轨迹帧被遮挡/碰撞时保留原图，避免播放器缺帧；保留真实目标BBox。
            cv2.imwrite(os.path.join(out, stem + "_obj.jpg"), raw,
                        [cv2.IMWRITE_JPEG_QUALITY, 98,
                         cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                         cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
            with open(os.path.join(ann_dir, stem + ".json"), "w",
                      encoding="utf-8") as f:
                json.dump({"frame": stem, "width": K["W"], "height": K["H"],
                           "objects": ann_objects, "frame_status": "track_hidden",
                           "alpha_file": os.path.basename(alpha_path), "alpha_status": "empty_track_hidden",
                           "postprocess": {"enabled":daylight_post_enabled,"applied":False,"reason":"no_visible_target"},
                           "telemetry":frame_info(os.path.basename(clip_root),_camera_name,stems,frame_idx,_ego_speeds[frame_idx],ann_objects,_speed_source),
                           "trajectory_mode": trajectory_mode}, f,
                          ensure_ascii=False, indent=2)
            try:
                os.remove(und_p)
            except OSError:
                pass
            continue

        fg_p = os.path.join(out, "_fg_%s.png" % stem)
        dep_p = os.path.join(out, "_depth_%s.npy" % stem)
        for stale in (fg_p, dep_p):
            if os.path.isfile(stale):
                os.remove(stale)
        # LIGHTS-PASSTHRU: 透传帧号/fps/车灯参数给 Blender
        c = {"bg": und_p, "K": K, "T": T.tolist(),"lighting":clip_lighting,
             "vehicles": vehicles, "out": fg_p,
             # DEPTH-ALL-FRAMES: 开启晴天后处理时需要每帧掩码，强制产出深度
             "depth_npy": dep_p,  # Body depth is required independently of occlusion/postprocessing.
             "daylight_post": daylight_post_enabled,
             "lighting_out": os.path.join(lighting_dir, stem + ".json"),
             "hdri_enabled": bool(pp.get("hdri_enabled", False)),
             "paint_coat_enabled": bool(pp.get("paint_coat_enabled", False)),
             "frame_idx": int(frame_idx),
             "fps": float(pp.get("fps", 10.0)),
             "params": dict(pp),
             "seed": stable_seed(clip_root,"canonical_samples") & 0xFFFF}
        cfp = os.path.join(render_config_dir, stem + ".json")
        with open(cfp, "w", encoding="utf-8") as f:
            json.dump(c, f, ensure_ascii=False)

        try:
            result = subprocess.run([BL, "--background", "--python-exit-code", "7", "--python", RP, "--", cfp],
                                    capture_output=True, timeout=900)
            if result.returncode:
                print("  [%s] Blender exit %d: %s" % (stem, result.returncode,
                      result.stderr.decode("utf-8", "replace")[-400:]))
                continue
            # Preserve light-material diagnostics from successful Blender runs.
            for line in result.stdout.decode("utf-8", "replace").splitlines():
                if "LIGHTING-V2" in line or "glass adjustment" in line or "lights f" in line or "lights surface" in line or "lights 失败" in line or "lights 未匹配" in line or "lights 未配置" in line or "灯组冲突" in line:
                    print("  [%s] %s" % (stem, line), flush=True)
        except Exception as e:
            print("  blender fail:", str(e)[:60])
            continue

        # 合成
        bg = cv2.imread(und_p)
        if bg is not None and os.path.isfile(fg_p):
            fg = cv2.imread(fg_p, cv2.IMREAD_UNCHANGED)
            if fg is not None and fg.shape[2] == 4:
                if fg.shape[:2] != bg.shape[:2]:
                    fg = cv2.resize(fg, (bg.shape[1], bg.shape[0]))
                if not os.path.isfile(dep_p):
                    raise RuntimeError('Missing body depth for rendered frame: ' + stem)
                from obj_occlusion_3d import radial_to_camera_z
                _depth = np.load(dep_p)
                if _depth.shape != bg.shape[:2]:
                    _depth = cv2.resize(_depth, (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_NEAREST)
                sd = radial_to_camera_z(_depth, Kn)
                rd = None
                foreground = None
                if gate3d and pp.get("occlusion", True) and os.path.isfile(dep_p):
                    from obj_occlusion_3d import (foreground_depth,
                                                  radial_to_camera_z,
                                                  composite)
                    foreground = _checker.veh
                    prior_xyz, prior_transform = None, None
                    if temporal_lidar_support is not None:
                        prior_stem, cloud = temporal_lidar_support
                        if 0. < float(stem)-float(prior_stem) <= .15:
                            prior_xyz = cloud
                            prior_transform = np.linalg.inv(ego_poses[stem]) @ ego_poses[prior_stem]
                    rd, rd_stat = foreground_depth(
                        lidar_xyz, Kn, Rr, tv_, _checker.veh,
                        max_fill_px=6.0, previous_xyz=prior_xyz,
                        previous_to_current=prior_transform)
                    _depth = np.load(dep_p)
                    if _depth.shape != bg.shape[:2]:
                        _depth = cv2.resize(_depth, (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_NEAREST)
                    sd = radial_to_camera_z(_depth, Kn)
                    comp, occ_stat = composite(bg, fg, sd, rd, _checker.veh, harmonizer=harmonizer,
                                               opacity_strength=float(pp.get("opacity_strength", 1.0)),
                                               unknown_policy='retain_unverified')
                    if clip_lighting['mode']=='night' and (pp.get('lights') or {}).get('enabled',True):
                        from obj_surface_lights import add_lamp_glow
                        _valid=np.isfinite(sd)&(sd>.05)&(sd<200.)
                        _real_ok=np.isfinite(rd)&(rd>.05)
                        from obj_occlusion_3d import visibility_gate
                        _allowed, _ = visibility_gate(sd, rd, _checker.veh,
                                                      unknown_policy='retain_unverified')
                        comp=add_lamp_glow(comp,fg,_allowed,_valid,vehicles,Kn,Rr,tv_)
                    print("  [%s] 3D门禁+遮挡 visible=%.3f lidar=%d" % (
                        stem, occ_stat["visible_ratio"], rd_stat["samples"]))
                elif gate3d and pp.get("occlusion", True):
                    print("  [%s] 缺少合成深度，跳过该帧避免错误遮挡" % stem)
                    continue
                else:
                    a = fg[:, :, 3:4].astype(np.float32) / 255.0
                    comp = (fg[:, :, :3].astype(np.float32) * a +
                            bg.astype(np.float32) * (1 - a))
                body_alpha = visible_body_alpha(fg, sd, rd, foreground,
                                                opacity_strength=float(pp.get('opacity_strength', 1.0)),
                                                unknown_policy='retain_unverified')
                if not cv2.imwrite(alpha_path, body_alpha):
                    raise IOError('Unable to write visible body alpha: ' + stem)
                from obj_depth_diagnostics import write_diagnostics
                try:
                    write_diagnostics(out, stem, sd, rd, foreground)
                except (OSError, cv2.error) as exc:
                    print(f'  [{stem}] OBJ diagnostics could not be saved: {exc}', flush=True)
                comp = np.clip(comp, 0, 255).astype(np.uint8)
                comp = postprocess(comp, body_alpha, enabled=daylight_post_enabled)
                comp = apply_profile(comp, body_alpha, sd, appearance)
                cv2.imwrite(os.path.join(out, stem + "_obj.jpg"),
                            comp,
                            [cv2.IMWRITE_JPEG_QUALITY, 98,
                             cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                             cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
                synth_objects = [o for o in ann_objects if o.get("source") == "synthetic"]
                if len(synth_objects) == 1 and occ_stat:
                    synth = synth_objects[0]
                    if occ_stat.get("visible_bbox"):
                        synth["bbox2d_sim"] = occ_stat["visible_bbox"]
                    else:
                        synth["bbox2d_sim"] = None
                        synth["bbox2d_projected"] = synth["bbox2d"]
                        synth["bbox2d"] = None
                        synth["in_front"] = False
                    synth["visible_ratio"] = round(
                        float(occ_stat["visible_ratio"]), 4)
                    synth["occluded"] = bool(
                        occ_stat["visible_ratio"] < 0.999)
                with open(os.path.join(ann_dir, stem + ".json"), "w",
                          encoding="utf-8") as f:
                    json.dump({"frame": stem, "width": K["W"],
                               "height": K["H"], "objects": ann_objects,
                               "frame_status": "synthetic",
                               "alpha_file":os.path.basename(alpha_path),
                               "alpha_status":"visible" if np.any(body_alpha) else "empty_occluded",
                               "occlusion":occ_stat, "real_depth_support":rd_stat,
                               "postprocess":{"enabled":daylight_post_enabled,"applied":bool(daylight_post_enabled and np.any(body_alpha)),
                                               "black_floor":.06,"chroma_gain":.9},
                               "telemetry":frame_info(os.path.basename(clip_root),_camera_name,stems,frame_idx,_ego_speeds[frame_idx],ann_objects,_speed_source),
                               "trajectory_mode": trajectory_mode}, f,
                              ensure_ascii=False, indent=2, allow_nan=False)
                n += 1
        for p in (fg_p, dep_p, und_p):
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except Exception:
                pass

    occlusion_review = []
    for _stem in stems:
        _ap = os.path.join(ann_dir, _stem + '.json')
        if os.path.isfile(_ap):
            with open(_ap, encoding='utf8') as _f:
                _occ = (json.load(_f).get('occlusion') or {})
            if _occ.get('unverified_visible_pixels', 0):
                occlusion_review.append({'frame':_stem, 'pixels':_occ['unverified_visible_pixels']})
    manifest = {
        "occlusion_policy":"retain_unverified",
        "occlusion_review_required":occlusion_review,
        "training_blockers":['occlusion_depth_unresolved'] if occlusion_review else [],
        "image_encoding":{"background":"lossless_png", "output":"jpeg_98_444"},
        "appearance_profile":clip_lighting,
        "lighting_request":pp.get('lighting') or {},
        "adaptive_appearance": appearance,
        "lighting_effective_dir":"lighting",
        "render_config_dir":"render_configs",
        "postprocess":{"enabled":daylight_post_enabled,"black_floor":.06,"chroma_gain":.9},
        "alpha_coverage":audit_alpha_coverage(out, stems[:1] if preview_first_frame else stems),
        "schema_version": 1, "trajectory_mode": trajectory_mode,
        "ego_pose_cache": cache_path, "source_clip": clip_root, "relative_speed_mps": relative_speed,
        "require_lidar_motion":bool(pp.get("require_lidar_motion")),
        "ego_speed_mps":ego_speed_profile(ego_poses,stems).tolist(),
        "ego_speed_source":"lidar_odometry" if trajectory_mode.startswith("kiss") else trajectory_mode,
        "track_count": len(plans), "target_trajectory_kind": _tmode,
        "asset_motions": [{'uid':a['sprite']['uid'],'class':a['class'],'motion':a.get('motion','straight'),'direction':a.get('direction','same')} for a in asset_specs],
        "plan_precheck": [p.get("precheck") for p in plans], "frames_requested": 1 if preview_first_frame else len(frames),
        "preview_first_frame": preview_first_frame,
        "frames_rendered": n, "records": trajectory_records,
        "ground_diagnostics": [p.get("ground_support") for p in plans],
        "training_eligible": False,
        "note": "persistent trajectory verified for preview; labels/export gate pending"
    }
    with open(os.path.join(out, "trajectory_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    if not manifest['alpha_coverage']['complete']:
        raise RuntimeError('Incomplete frame/alpha output; see trajectory_manifest.json alpha_coverage')
    print("canonical 产出 %d 帧, 轨迹模式=%s" % (n, trajectory_mode))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()

    cfg = json.load(open(a.config, encoding="utf-8"))
    if (cfg.get("params") or {}).get("render_mode") == "real3d_preview":
        from obj_real3d_preview import main as run_real3d_preview
        return run_real3d_preview(a.config)
    batch, clip = cfg["batch"], cfg["clip"]
    pp = cfg["params"]
    out = cfg["out"]

    refresh()

    count = int(pp.get("count", 3))
    cls = str(pp.get("cls", "cone"))
    dmin = float(pp.get("dist_min", 8))
    dmax = float(pp.get("dist_max", 28))
    lat = float(pp.get("lat", 3.0))
    scl = float(pp.get("scale", 1.0))
    shadow = float(pp.get("shadow", 0.35))
    use_occ = bool(pp.get("occlusion", True))
    light_mode = str(pp.get("light", "auto"))

    # 定位 clip
    clips = list_clips()
    clip_dir = None
    for name, p, src in clips:
        if name != batch:
            continue
        cand = os.path.join(p, clip)
        if any(os.path.isdir(os.path.join(cand, cam)) for cam in ("cam_st_x2f_front", "cam_st_x8d_front", "cam_ld_x8d_front", "cam_hk_x8b_front")):
            clip_dir = cand
            break
    if not clip_dir:
        raise SystemExit("找不到 clip: %s/%s" % (batch, clip))

    # FULL-CLIP-OBJ: OBJ 以 clip 为单位，渲染整个 clip
    _all_frames = list_clip_frames(clip_dir)
    _nf_lim = cfg.get("frames", None)
    try:
        _nf_lim = int(_nf_lim) if _nf_lim not in (None, "", 0) else 0
    except Exception:
        _nf_lim = 0
    frames = _all_frames[:_nf_lim] if _nf_lim > 0 else _all_frames
    print("渲染整 clip: %d 帧" % len(frames))
    if not frames:
        raise SystemExit("无帧")

    # 标定
    lab0 = load_frame_labels(clip_dir, xml_path=frames[0][1])
    if lab0 is None:
        raise SystemExit("无标定")
    cam = lab0["camera"]

    is_night = "night" in batch.lower()
    light = ("night" if (light_mode == "auto" and is_night)
             else ("auto" if light_mode == "auto" else light_mode))
    if light == "auto":
        light = "day"

    sp, meta = find_sprite(cls, light, asset_id=pp.get('asset_id') or None)
    if sp is None:
        raise SystemExit("无素材: " + cls)

    # Resolve every requested asset up front; never silently substitute another.
    specs=[]
    for item in (pp.get('asset_specs') or [{'uid':sp.get('uid') if isinstance(sp,dict) else None,'class':cls}]):
        one, _ = find_sprite(str(item['class']),light,asset_id=item.get('uid'))
        if not isinstance(one,dict) or not one.get('_canon3d') or not os.path.isfile(one.get('path') or ''):
            raise ValueError('无法读取指定的 3D 素材: %s'%item.get('uid'))
        specs.append({'sprite':one,'class':str(item['class']),'motion':item.get('motion','straight'),'direction':item.get('direction','same'),'placement':item.get('placement')})
    # CANON-BRANCH: canonical 3D 模型 -> 走 Blender 渲染
    if isinstance(sp, dict) and sp.get("_canon3d"):
        print("渲染(canonical 3D): cls=%s uid=%s lwh=%s" % (
            cls, sp.get("uid"), sp.get("lwh")))
        _run_canonical_branch(cfg, pp, frames, out, sp, cls,
                              dmin, dmax, lat, scl, asset_specs=specs)
        print("产出完成 -> %s" % out)
        return
    # SIZE-UNIFY + AR-ADAPT: 尺寸计算
    #   高度 H 取类别标准值（决定接地与高度）
    #   横向宽度按【贴片自身 alpha 宽高比】反推，避免拉长压扁
    sz = (meta or {}).get("size_m") or _real_patch_size(cls)
    h_m = float(sz.get("height", 1.5)) * scl
    w_m = float(sz.get("width", 1.0)) * scl

    # REAR-VIEW-MODE: 后视图抠图 -> 横向宽度用【车宽】，不是车长
    _src = (meta or {}).get("source", "")
    if _src == "real_cutout":
        l_m = w_m                       # 后视图看到的就是车宽
    else:
        l_m = float(sz.get("length", 4.5)) * scl

    print("渲染: cls=%s count=%d dist=[%.0f,%.0f] lat=±%.1f scale=%.2f sprite=%s"
          % (cls, count, dmin, dmax, lat, scl,
             (meta or {}).get("source", "?")))
    # SIZE-DEBUG
    print("SIZE: h_m=%.2f  l_m=%.2f  w_m=%.2f  sprite=%dx%d  ar=%.2f"
          % (h_m, l_m, w_m, sp.shape[1], sp.shape[0],
             sp.shape[1] / max(sp.shape[0], 1)))

    n = 0
    for img_p, xml_n in frames:
        stem = os.path.splitext(os.path.basename(img_p))[0]
        bg = cv2.imread(img_p)
        if bg is None:
            continue
        h, w = bg.shape[:2]

        if HAS_MASKS and use_occ:
            try:
                road = road_mask(bg)
                fg = foreground_mask(bg, road)
                hood = hood_mask(bg, frac=0.18)
                protect = np.clip(np.maximum(fg, hood), 0, 1)
            except Exception:
                protect = np.zeros((h, w), np.float32)
        else:
            protect = np.zeros((h, w), np.float32)

        out_im = bg.copy()

        # 均匀分布在 [dmin, dmax] × [-lat, lat]
        import random
        rng = random.Random(hash(stem) & 0xFFFFFFFF)
        positions = []
        for i in range(count):
            x = dmin + (dmax - dmin) * (i + 0.5) / max(count, 1)
            y = rng.uniform(-lat, lat)
            positions.append((x, y))
        positions.sort(key=lambda p: -p[0])

        # OBJ-3FIX: 贴片先裁紧 + 不透明化，保证轮胎贴地
        sp_c, _cbox = crop_sprite_by_alpha(sp)
        sp_c = solidify_alpha(sp_c, edge_px=1, feather_px=1)

        for x, y in positions:
            quad = project_quad(cam, x, y, l_m, h_m, w_m)
            if quad is None:
                continue
            if quad[:, 0].max() < 0 or quad[:, 0].min() > w:
                continue
            if quad[:, 1].max() < 0 or quad[:, 1].min() > h:
                continue

            sh, sw = sp_c.shape[:2]
            src = np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1],
                            [0, sh - 1]], np.float32)
            Pm = cv2.getPerspectiveTransform(src, quad)

            a = sp_c[..., 3].astype(np.float32) / 255.0
            rgb = sp_c[..., :3].astype(np.float32)
            prem = rgb * a[..., None]

            a_w = cv2.warpPerspective(a, Pm, (w, h), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=0)
            p_w = cv2.warpPerspective(prem, Pm, (w, h),
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=(0, 0, 0))
            a_w = np.clip(a_w, 0, 1)
            straight = np.divide(p_w, np.maximum(a_w[..., None], 1e-6))
            straight[a_w <= 1e-4] = 0

            # OBJ-3FIX: 接触阴影（紧贴底边，窄带，非正圆盘）
            if shadow > 0.01:
                shm = contact_shadow(h, w, quad, strength=1.0,
                                     opacity=0.32 * (shadow / 0.35
                                                     if shadow > 0 else 1.0),
                                     spread=0.18, rise=0.10)
                out_im = (out_im.astype(np.float32)
                          * (1 - shm[..., None])).astype(np.uint8)

            # OBJ-3FIX: 不再对前景整体乘全局透明度
            #   只在车道线保护区域做混合（车辆遮挡车道线时）
            keep = a_w * (1.0 - protect)
            out_im = (out_im.astype(np.float32) * (1 - keep[..., None])
                      + straight * keep[..., None])
            # 车身主体直接覆盖（alpha 已是 255）
            body = (a_w > 0.98) & (protect < 0.01)
            if body.any():
                out_im[body] = straight[body]
            out_im = np.clip(out_im, 0, 255).astype(np.uint8)

        op = os.path.join(out, stem + "_obj.jpg")
        cv2.imwrite(op, out_im, [cv2.IMWRITE_JPEG_QUALITY, 93])
        n += 1

    print("产出 %d 帧 → %s" % (n, out))


if __name__ == "__main__":
    main()
