#!/usr/bin/env python3
"""Conservative LiDAR/semantic-mask occlusion for synthetic OBJ renders.

All arrays must be in the same undistorted pinhole image space.  Unknown depth
inside a real foreground mask is treated as occluded (fail closed).
"""
import cv2
import numpy as np


def project_lidar(xyz, K, R, t, image_shape):
    """Project synchronized LiDAR XYZ; keep the nearest sample per pixel."""
    pts = np.asarray(xyz, np.float64)
    k = np.asarray(K, np.float64).reshape(3, 3)
    r = np.asarray(R, np.float64).reshape(3, 3)
    tv = np.asarray(t, np.float64).reshape(3)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("xyz must have shape Nx3")
    h, w = image_shape[:2]
    pc = pts @ r.T + tv
    z = pc[:, 2]
    valid = np.isfinite(pc).all(axis=1) & (z > 0.05)
    u = np.zeros(len(pts), np.int32)
    v = np.zeros(len(pts), np.int32)
    u[valid] = np.rint(k[0, 0] * pc[valid, 0] / z[valid] +
                       k[0, 2]).astype(np.int32)
    v[valid] = np.rint(k[1, 1] * pc[valid, 1] / z[valid] +
                       k[1, 2]).astype(np.int32)
    valid &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z = u[valid], v[valid], z[valid].astype(np.float32)
    depth = np.full((h, w), np.nan, np.float32)
    if len(z):
        order = np.argsort(z)[::-1]  # far first, nearest assignment wins
        depth[v[order], u[order]] = z[order]
    return depth


def foreground_depth(xyz, K, R, t, foreground_mask, max_fill_px=6.0, adaptive_fill=True,
                     previous_xyz=None, previous_to_current=None):
    """Build sparse real-foreground depth and fill only locally inside mask."""
    mask = np.asarray(foreground_mask).astype(bool)
    sparse = project_lidar(xyz, K, R, t, mask.shape)
    sparse[~mask] = np.nan
    known = np.isfinite(sparse)
    temporal_samples = 0
    # A far component with just two current returns can flicker between
    # supported/unknown. Borrow one adjacent scan only inside that same current
    # mask and only if current depth corroborates the transformed far returns.
    # Never borrow for near objects or components with no current evidence.
    if previous_xyz is not None and previous_to_current is not None:
        prior = np.asarray(previous_xyz, np.float64)
        transform = np.asarray(previous_to_current, np.float64)
        if prior.ndim != 2 or prior.shape[1] != 3 or transform.shape != (4,4):
            raise ValueError('invalid temporal LiDAR support')
        warped = prior @ transform[:3,:3].T + transform[:3,3]
        older = project_lidar(warped, K, R, t, mask.shape)
        n0, cc = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        for cid in range(1,n0):
            region = cc == cid
            current = sparse[region & known]
            if len(current)<2: continue
            lo,hi=np.percentile(current,[5,95]);median=float(np.median(current))
            if median<100. or hi-lo>max(2.,.08*median): continue
            allowed=region & ~known & np.isfinite(older) & (older>=100.)
            allowed &= np.abs(older-median)<=max(3.,.05*median)
            sparse[allowed]=older[allowed]
            temporal_samples += int(allowed.sum())
        known = np.isfinite(sparse)
    out = sparse.copy()
    if not known.any():
        return out, {"samples": 0, "filled": 0}

    from scipy.spatial import cKDTree
    # 不跨不相连的前景区域传播深度：相邻车辆/行人的稀疏点不能互相填充。
    extended_pixels = 0
    coherent_components = 0
    n, components = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    for component in range(1, n):
        region = components == component
        ky, kx = np.where(known & region)
        if not len(kx):
            continue
        hy, hx = np.where(region & ~known)
        if not len(hx):
            continue
        tree = cKDTree(np.column_stack((kx, ky)))
        distance, index = tree.query(np.column_stack((hx, hy)), k=1)
        radius = float(max_fill_px)
        fill = distance <= radius
        # Use local depth agreement rather than a whole-component median:
        # adjacent real objects can share one connected semantic component.
        if adaptive_fill and len(kx) >= 3:
            ry, rx = np.where(region)
            diagonal = float(np.hypot(np.ptp(rx)+1, np.ptp(ry)+1))
            radius = max(radius, min(48., .75*diagonal))
            d3, i3 = tree.query(np.column_stack((hx, hy)), k=3)
            z3 = sparse[ky[i3], kx[i3]]
            median = np.median(z3, axis=1)
            agreement = np.ptp(z3, axis=1) <= np.maximum(2., .08*median)
            local_radius = np.where(median >= 100., radius, np.minimum(radius, 32.))
            supported = agreement & (d3[:,2] <= local_radius*1.5)
            extension = supported & (distance <= local_radius)
            if extension.any(): coherent_components += 1
            fill |= extension
        extended_pixels += int(((distance > float(max_fill_px)) & fill).sum())
        out[hy[fill], hx[fill]] = sparse[ky[index[fill]], kx[index[fill]]]
    return out, {"samples": int(known.sum()),
                 "filled": int(np.isfinite(out).sum()),
                 "extended_pixels": extended_pixels,
                 "coherent_components": coherent_components,
                 "temporal_samples": temporal_samples}


def radial_to_camera_z(radial_depth, K):
    """Convert Blender Z-pass ray distance to OpenCV optical-axis depth."""
    d = np.asarray(radial_depth, np.float32)
    k = np.asarray(K, np.float64).reshape(3, 3)
    h, w = d.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    ray_norm = np.sqrt(1.0 + ((xx - k[0, 2]) / k[0, 0]) ** 2 +
                       ((yy - k[1, 2]) / k[1, 1]) ** 2)
    return d / ray_norm


def visibility_gate(synth_camera_z, real_depth, foreground_mask,
                    tolerance_m=.35, unknown_policy='hide'):
    """One visibility decision for RGB, body alpha and lamp glow.

    `retain_unverified` is a review render: a semantic response with no
    measured depth must not punch arbitrary holes in synthetic geometry.
    Unresolved pixels remain explicitly unverified, never training-certified.
    Known foreground depths always retain the usual nearest-surface test.
    """
    if unknown_policy not in ('hide', 'retain_unverified'):
        raise ValueError('invalid unknown-depth policy')
    sd = np.asarray(synth_camera_z)
    rd = np.asarray(real_depth)
    mask = np.asarray(foreground_mask, bool)
    if sd.shape != rd.shape or sd.shape != mask.shape:
        raise ValueError('visibility shape mismatch')
    valid = np.isfinite(sd) & (sd > .05) & (sd < 200.)
    measured = np.isfinite(rd) & (rd > .05)
    unresolved = valid & mask & ~measured
    permitted = (~mask) | (valid & measured & (sd < rd - tolerance_m))
    if unknown_policy == 'retain_unverified':
        permitted |= unresolved
    return permitted, unresolved


def composite(bg_bgr, fg_rgba, synth_camera_z, real_depth,
              foreground_mask, tolerance_m=0.35, harmonizer=None, opacity_strength=1.0,
              unknown_policy='hide'):
    """Composite with real foreground occlusion and return diagnostics.

    Pixels in a real foreground mask are visible only when both depths are
    known and the synthetic surface is clearly closer.  This prevents a
    relaxed 2D placement gate from painting through real vehicles.
    """
    bg = np.asarray(bg_bgr)
    fg = np.asarray(fg_rgba)
    h, w = bg.shape[:2]
    if fg.shape[:2] != (h, w):
        fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
    if fg.ndim != 3 or fg.shape[2] != 4:
        raise ValueError("fg_rgba must have four channels")
    sd = np.asarray(synth_camera_z, np.float32)
    rd = np.asarray(real_depth, np.float32)
    if sd.shape != (h, w):
        sd = cv2.resize(sd, (w, h), interpolation=cv2.INTER_NEAREST)
    if rd.shape != (h, w):
        raise ValueError("real_depth shape mismatch")

    mask = np.asarray(foreground_mask).astype(bool)
    if mask.shape != (h, w):
        raise ValueError("foreground_mask shape mismatch")
    alpha = fg[:, :, 3].astype(np.float32) / 255.0
    synth_z = sd
    # Blender 无命中背景可能是极大有限值而非 inf；必须设物理上限，
    # 否则透明背景/Shadow Catcher 会被误认成车体并撑大 BBox。
    sd_ok = np.isfinite(synth_z) & (synth_z > 0.05) & (synth_z < 200.0)
    rd_ok = np.isfinite(rd) & (rd > 0.05)
    permitted, unresolved = visibility_gate(sd, rd, mask, float(tolerance_m), unknown_policy)
    quality = {'applied':False}
    if harmonizer is not None:
        fg, quality = harmonizer.apply(bg, fg, (fg[:,:,3] > 8) & sd_ok & permitted, mask)
    strength = float(opacity_strength)
    if not np.isfinite(strength) or not 0.0 <= strength <= 2.0:
        raise ValueError('目标不透明度强度须在 0 到 2 之间')
    # Apply only to surface pixels, never to the transparent shadow catcher.
    alpha[sd_ok] = np.clip(alpha[sd_ok] * strength, 0.0, 1.0)
    alpha *= permitted.astype(np.float32)
    a = alpha[:, :, None]
    out = fg[:, :, :3].astype(np.float32) * a + bg.astype(np.float32) * (1.0 - a)
    original = fg[:, :, 3] > 8
    # Shadow Catcher 也写 alpha，但没有合成车辆深度。BBox/可见率只能
    # 统计 depth 有效的车体像素，否则框会扩到整片投影阴影。
    body = original & sd_ok
    visible = body & permitted
    if visible.any():
        vy, vx = np.where(visible)
        visible_bbox = [int(vx.min()), int(vy.min()),
                        int(vx.max()) + 1, int(vy.max()) + 1]
    else:
        visible_bbox = None
    return np.clip(out, 0, 255).astype(np.uint8), {
        "alpha_pixels": int(body.sum()),
        "visible_pixels": int(visible.sum()),
        "visible_ratio": float(visible.sum() / max(body.sum(), 1)),
        "unknown_foreground_hidden": int((body & unresolved & ~permitted).sum()),
        "unknown_policy": unknown_policy,
        "unverified_visible_pixels": int((body & unresolved & permitted).sum()),
        "occlusion_verified": not bool((body & unresolved).any()),
        "visible_bbox": visible_bbox,
        "harmonization": quality,
    }
