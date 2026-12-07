"""Optional, deterministic body-only adjustment BEFORE the final image encode."""
import cv2
import numpy as np


def audit_alpha_coverage(out_dir, stems):
    import json
    from pathlib import Path
    root = Path(out_dir)
    report = dict(total=len(stems), rendered=0, hidden=0, masks=0, missing=[])
    for stem in stems:
        annotation = root / 'annotations' / (stem + '.json')
        if not annotation.is_file():
            report['missing'].append(dict(stem=stem, reason='missing_annotation'))
            continue
        data = json.loads(annotation.read_text(encoding='utf-8'))
        status = data.get('frame_status')
        report['rendered' if status == 'synthetic' else 'hidden'] += 1
        try:
            alpha = read_alpha(root / (stem + '_alpha.png'))
            if alpha.shape != (data['height'], data['width']):
                raise ValueError('alpha_shape_mismatch')
            if status == 'track_hidden' and np.any(alpha):
                raise ValueError('hidden_frame_has_nonzero_alpha')
            if data.get('alpha_status') == 'visible' and not np.any(alpha):
                raise ValueError('visible_frame_has_empty_alpha')
            report['masks'] += 1
        except (ValueError, KeyError) as exc:
            report['missing'].append(dict(stem=stem, reason=str(exc)))
    report['complete'] = not report['missing'] and report['masks'] == len(stems)
    return report


def read_alpha(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError('Unreadable alpha: %s' % path)
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return image[:, :, 3]
    raise ValueError('Alpha must be a single-channel mask or RGBA, never RGB brightness')


def visible_body_alpha(fg_rgba, camera_depth, real_depth=None, foreground=None,
                       opacity_strength=1., tolerance_m=.35, unknown_policy='hide'):
    fg = np.asarray(fg_rgba)
    depth = np.asarray(camera_depth)
    if fg.ndim != 3 or fg.shape[2] != 4 or depth.shape != fg.shape[:2]:
        raise ValueError('Body alpha/depth shape mismatch')
    valid = np.isfinite(depth) & (depth > .05) & (depth < 200.)
    permitted = valid.copy()
    if foreground is not None:
        rd = np.asarray(real_depth)
        mask = np.asarray(foreground, bool)
        if rd.shape != depth.shape or mask.shape != depth.shape:
            raise ValueError('Occlusion shape mismatch')
        from obj_occlusion_3d import visibility_gate
        gate, _ = visibility_gate(depth, rd, mask, tolerance_m, unknown_policy)
        permitted &= gate
    strength = float(opacity_strength)
    if not np.isfinite(strength) or not 0 <= strength <= 2:
        raise ValueError('Invalid opacity strength')
    alpha = np.clip(fg[:, :, 3].astype(np.float32) * strength, 0, 255)
    return np.where(permitted, alpha, 0).astype(np.uint8)


def postprocess(img_bgr, alpha_u8, black_floor=.06, chroma_gain=.9, enabled=False):
    """Display-space appearance adjustment, not a linear-light renderer.

    No blur/feather, no geometry changes, no pixels changed outside visible alpha.
    Unknown/missing alpha is an error when enabled, never silently skipped.
    """
    if not enabled:
        return img_bgr
    image = np.asarray(img_bgr)
    alpha = np.asarray(alpha_u8)
    if image.dtype != np.uint8 or alpha.shape != image.shape[:2] or alpha.ndim != 2:
        raise ValueError('Invalid image/body alpha')
    if not 0 <= black_floor <= .2 or not 0 <= chroma_gain <= 1:
        raise ValueError('Invalid postprocess settings')
    active = alpha > 0
    if not active.any():
        return image.copy()
    # Work on occupied pixels only. Fixed per-clip coefficients avoid frame statistics flicker.
    pixels = image[active].astype(np.float32) / 255.
    toe = black_floor * np.power(np.clip(1. - pixels / .32, 0, 1), 2.2)
    adjusted = np.clip(pixels + toe, 0, 1)
    yc = cv2.cvtColor((adjusted.reshape(-1, 1, 3) * 255).astype(np.uint8), cv2.COLOR_BGR2YCrCb).astype(np.float32)
    yc[:, :, 1:] = 128. + (yc[:, :, 1:] - 128.) * chroma_gain
    adjusted = cv2.cvtColor(np.clip(yc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR).reshape(-1, 3)
    a = alpha[active].astype(np.float32)[:, None] / 255.
    out = image.copy()
    out[active] = np.rint(adjusted * a + image[active] * (1. - a)).clip(0, 255).astype(np.uint8)
    return out
