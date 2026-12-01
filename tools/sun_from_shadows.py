#!/usr/bin/env python3
"""从真实车辆阴影反推太阳方位角/高度角（BEV 地面平面求解，不在像素平面量角度）。

流程：
  1. 解析标注 XML：相机内外参 K/R/t + 真实车辆 3D 框（objWx/Wy/Wz/L/W/H/Yaw）
  2. 车辆地面足迹投影到图像，向外扩 ring 宽 2.5m
  3. ring 内求路面中位亮度，暗于 0.65×记为阴影候选
  4. 阴影像素反投影到 Z=0 地面，剔除落在足迹多边形内部的点（车底 AO 无方向性）
  5. 以足迹中心为原点求阴影瓣主方向 → 太阳来光方向取反
  6. 多帧按「阴影像素数 × 对比度」加权聚合，输出 az / el / 天气 / 置信度

用法:
    python sun_from_shadows.py <clip_dir> [--frames 8] [--ring 2.5]
"""
import argparse
import glob
import math
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

sys.path.insert(0, '/opt/ue5_synth/tools')
from real_calib import body_to_pixel_real  # noqa: E402


def parse_xml(path):
    root = ET.parse(path).getroot()
    cam = root.find('.//cam_st_x8d_front')
    iv = [float(cam.find('intrinsic_matrix%d' % i).text) for i in range(9)]
    K = np.array(iv).reshape(3, 3)
    rv = [float(cam.find('rotation_vector%d' % i).text) for i in range(3)]
    tv = np.array([float(cam.find('translation_vector%d' % i).text) for i in range(3)])
    th = np.linalg.norm(rv)
    if th < 1e-9:
        R = np.eye(3)
    else:
        k = np.array(rv) / th
        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * (Kx @ Kx)
    objs = []
    for o in root.iter():
        if o.findtext('objWx') is not None:
            try:
                objs.append({
                    'x': float(o.findtext('objWx') or 0),
                    'y': float(o.findtext('objWy') or 0),
                    'l': float(o.findtext('objLength') or 4.5),
                    'w': float(o.findtext('objWidth') or 1.8),
                    'h': float(o.findtext('objHeight') or 1.5),
                    'yaw': float(o.findtext('objYaw') or 0),
                })
            except Exception:
                pass
    return {'fx': K[0, 0], 'fy': K[1, 1], 'cx': K[0, 2], 'cy': K[1, 2],
            'K': K, 'R': R, 't': tv}, objs


def footprint_poly(obj):
    """车辆地面足迹四角（body 系）。"""
    hl, hw = obj['l'] / 2.0, obj['w'] / 2.0
    c, s = math.cos(obj['yaw']), math.sin(obj['yaw'])
    loc = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    Rz = np.array([[c, -s], [s, c]])
    return loc @ Rz.T + np.array([obj['x'], obj['y']])


def in_poly(pts, poly):
    """向量化点在多边形内判定。"""
    inside = np.zeros(len(pts), bool)
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        cond = ((a[1] > pts[:, 1]) != (b[1] > pts[:, 1]))
        with np.errstate(divide='ignore', invalid='ignore'):
            xint = (b[0] - a[0]) * (pts[:, 1] - a[1]) / (b[1] - a[1] + 1e-12) + a[0]
        inside ^= cond & (pts[:, 0] < xint)
    return inside


def ground_grid(cam, u0, u1, v0, v1, step=2):
    """像素网格 → 地面坐标（向量化单应反解）。"""
    us = np.arange(u0, u1, step, dtype=np.float64)
    vs = np.arange(v0, v1, step, dtype=np.float64)
    if len(us) == 0 or len(vs) == 0:
        return None
    U, V = np.meshgrid(us, vs)
    U = U.ravel(); V = V.ravel()
    K = cam['K']; R = cam['R']; t = cam['t']
    H = K @ np.column_stack([R[:, :2], t])
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    p = np.stack([U, V, np.ones_like(U)], axis=1) @ Hi.T
    with np.errstate(divide='ignore', invalid='ignore'):
        x = p[:, 0] / p[:, 2]
        y = p[:, 1] / p[:, 2]
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0.5)
    return U[ok].astype(int), V[ok].astype(int), x[ok], y[ok]


def estimate_frame(img_path, xml_path, ring=2.5, min_range=10.0, max_range=48.0):
    cam, objs = parse_xml(xml_path)
    img = cv2.imread(img_path)
    if img is None:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H_, W_ = gray.shape
    out = []
    for obj in objs:
        rng = math.hypot(obj['x'], obj['y'])
        if not (min_range <= rng <= max_range):
            continue
        poly = footprint_poly(obj)
        # 足迹投影到图像，取包围盒
        uv, z, ok = body_to_pixel_real(cam, np.column_stack([poly, np.zeros(4)]))
        if not ok.all():
            continue
        u0 = max(0, int(np.nanmin(uv[:, 0])) - 260)
        u1 = min(W_, int(np.nanmax(uv[:, 0])) + 260)
        v0 = max(0, int(np.nanmin(uv[:, 1])) - 90)
        v1 = min(H_, int(np.nanmax(uv[:, 1])) + 300)
        g = ground_grid(cam, u0, u1, v0, v1, step=2)
        if g is None:
            continue
        U, V, gx, gy = g
        # ring：距足迹中心 <= (半对角 + ring)
        cx, cy = obj['x'], obj['y']
        d = np.hypot(gx - cx, gy - cy)
        rad = 0.5 * math.hypot(obj['l'], obj['w']) + ring
        near = d <= rad
        if near.sum() < 200:
            continue
        inside = in_poly(np.column_stack([gx, gy]), poly)
        vals = gray[V, U]
        # 路面基准：ring 内非车体像素的中位亮度（先剔除最暗 25% 与最亮 10%，避开标线）
        cand = vals[near & ~inside]
        if cand.size < 100:
            continue
        road = float(np.percentile(cand, 60))
        shadow_thr = 0.65 * road
        shadow = near & ~inside & (vals < shadow_thr)
        if shadow.sum() < 60:
            continue
        sx, sy, sv = gx[shadow], gy[shadow], vals[shadow]
        wgt = np.clip((shadow_thr - sv) / max(road, 1.0), 0.0, 1.0) + 0.05
        # 阴影相对足迹中心的偏移方向（BEV）
        dx, dy = sx - cx, sy - cy
        L = np.hypot(dx, dy)
        keep = L > 0.35
        if keep.sum() < 40:
            continue
        ux = float((dx[keep] * wgt[keep]).sum() / wgt[keep].sum())
        uy = float((dy[keep] * wgt[keep]).sum() / wgt[keep].sum())
        norm = math.hypot(ux, uy)
        if norm < 1e-6:
            continue
        ux, uy = ux / norm, uy / norm
        # 方向集中度 R（0~1）
        ang = np.arctan2(dy[keep], dx[keep])
        R = math.hypot(float(np.cos(ang).mean()), float(np.sin(ang).mean()))
        # 高度角：阴影最长凸出 / 车高
        Lmax = float(np.percentile(L[keep], 95))
        el = math.degrees(math.atan2(obj['h'], max(Lmax, 0.3)))
        el = float(np.clip(el, 25.0, 68.0))
        contrast = float((road - sv.mean()) / max(road, 1.0))
        out.append({
            'obj': obj, 'range': rng, 'R': R, 'el': el,
            'shadow_dir': (ux, uy), 'sun_dir': (-ux, -uy),
            'n': int(shadow.sum()), 'contrast': contrast,
            'Lmax': Lmax, 'road': road,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('clip')
    ap.add_argument('--frames', type=int, default=8)
    ap.add_argument('--ring', type=float, default=2.5)
    a = ap.parse_args()

    cam_dir = os.path.join(a.clip, 'cam_st_x8d_front')
    xml_dir = os.path.join(a.clip, 'label_lidar_hs_pandar128_topmiddle')
    imgs = sorted(glob.glob(os.path.join(cam_dir, '*.jpg')))
    if not imgs:
        print('无图像'); return 1
    idxs = np.linspace(0, len(imgs) - 1, a.frames).astype(int)
    allv = []
    print('  帧号  目标  距离  R     高度角  阴影方向(ego)      阴影像素  对比度')
    for i in idxs:
        stem = os.path.splitext(os.path.basename(imgs[i]))[0]
        xml = os.path.join(xml_dir, stem + '.xml')
        if not os.path.isfile(xml):
            continue
        res = estimate_frame(imgs[i], xml, ring=a.ring)
        for k, r in enumerate(res):
            print('  %-8s #%d  %5.1fm %.2f  %5.1f°  (%+.2f,%+.2f)  %6d   %.2f'
                  % (stem[-6:], k, r['range'], r['R'], r['el'],
                     r['shadow_dir'][0], r['shadow_dir'][1], r['n'], r['contrast']))
            allv.append(r)

    if not allv:
        print('无合格样本 → 回退阴天中性预设')
        return 0

    w = np.array([r['n'] * max(r['contrast'], 0.01) for r in allv])
    sx = np.array([r['sun_dir'][0] for r in allv])
    sy = np.array([r['sun_dir'][1] for r in allv])
    el = np.array([r['el'] for r in allv])
    R = np.array([r['R'] for r in allv])
    msx = float((sx * w).sum() / w.sum())
    msy = float((sy * w).sum() / w.sum())
    nrm = math.hypot(msx, msy)
    if nrm < 1e-6:
        print('方向退化 → 回退阴天预设'); return 0
    msx, msy = msx / nrm, msy / nrm
    az_ego = math.degrees(math.atan2(msy, msx)) % 360.0
    el_avg = float((el * w).sum() / w.sum())
    R_avg = float((R * w).sum() / w.sum())
    conf = R_avg * min(1.0, len(allv) / 6.0)

    print()
    print('  === 聚合结果（clip 级固定）===')
    print('  太阳来光方向(ego)  : (%+.3f, %+.3f)' % (msx, msy))
    print('  az_ego = atan2(dy,dx)      : %.1f°' % az_ego)
    print('  高度角                     : %.1f°' % el_avg)
    print('  方向集中度 R               : %.3f' % R_avg)
    print('  置信度                     : %.2f' % conf)
    print('  天气判定                   : %s' % ('晴（硬影）' if R_avg > 0.35 else '阴（软影）'))
    print()
    print('  候选映射到 Blender rotation_euler.z：')
    for name, val in (
        ('az_ego', az_ego),
        ('180 - az_ego', (180 - az_ego) % 360),
        ('270 - az_ego', (270 - az_ego) % 360),
        ('90 - az_ego', (90 - az_ego) % 360),
        ('-az_ego', (-az_ego) % 360),
    ):
        print('    %-14s → %6.1f°   (与人工 325° 差 %+.1f°)'
              % (name, val, ((val - 325 + 180) % 360) - 180))
    return 0


if __name__ == '__main__':
    sys.exit(main())
