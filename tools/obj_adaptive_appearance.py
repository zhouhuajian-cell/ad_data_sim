"""Clip-stable, bounded display-space fusion for daylight OBJ renders."""
import cv2
import numpy as np


def estimate_profile(sample_frames):
    """Use neutral sky and road pixels only when several frames agree."""
    samples = []
    observed = 0
    for frame in sample_frames:
        observed += 1
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            continue
        image = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        sky = image[10:55, 48:272]
        sky_hsv = hsv[10:55, 48:272]
        road_hsv = hsv[107:143, 102:218]
        sky_pixels = (sky_hsv[:, :, 1] < 40) & (sky_hsv[:, :, 2] >= 130) & (sky_hsv[:, :, 2] <= 235)
        neutral_road = (road_hsv[:, :, 1] < 48) & (road_hsv[:, :, 2] >= 70) & (road_hsv[:, :, 2] <= 180)
        if sky_pixels.mean() < .65 or neutral_road.mean() < .65:
            continue
        values = sky_hsv[:, :, 2][sky_pixels]
        if np.ptp(np.percentile(values, [10, 90])) > 45:
            continue
        samples.append((np.median(sky[sky_pixels], axis=0), float(np.median(road_hsv[:, :, 2][neutral_road]))))
    if len(samples) < 3 or len(samples) * 2 <= observed:
        return {'enabled': False, 'reason': 'insufficient_neutral_daylight', 'samples': len(samples)}
    colors = np.asarray([sample[0] for sample in samples])
    road = np.asarray([sample[1] for sample in samples])
    if np.ptp(road) > 25 or np.max(np.ptp(colors, axis=0)) > 25:
        return {'enabled': False, 'reason': 'unstable_exposure', 'samples': len(samples)}
    return {'enabled': True, 'reason': 'stable_neutral_daylight', 'samples': len(samples),
            'sky_bgr': np.median(colors, axis=0).tolist(),
            'haze_beta': float(np.clip(np.median(road) / 50000., .0014, .0026)),
            'edge_sigma': .5}


def apply_profile(image, alpha, camera_depth, profile):
    """Change visible vehicle RGB only, sampling blur from supported pixels."""
    if not profile['enabled']:
        return image
    ys, xs = np.nonzero(alpha)
    if not len(xs):
        return image
    roi = np.s_[max(0, ys.min()-3):ys.max()+4, max(0, xs.min()-3):xs.max()+4]
    crop = image[roi].astype(np.float32)
    weights = alpha[roi].astype(np.float32) / 255.
    depth = camera_depth[roi]
    valid_depth = np.where(np.isfinite(depth) & (depth > 0) & (depth < 200), depth, 0.)
    haze = np.minimum(.05, -np.expm1(-profile['haze_beta'] * valid_depth))
    # Keep bright paint and light signatures close to their rendered values.
    luma = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    haze *= np.clip((195. - luma) / 120., 0., 1.)
    adjusted = crop + (np.asarray(profile['sky_bgr'], np.float32) - crop) * haze[:, :, None]
    support = (weights >= .85).astype(np.float32)
    sigma = profile['edge_sigma']
    blurred_support = cv2.GaussianBlur(support, (0, 0), sigma)
    premultiplied = cv2.GaussianBlur(adjusted * support[:, :, None], (0, 0), sigma)
    interior = (support > 0) & (blurred_support >= .95)
    adjusted[interior] = premultiplied[interior] / blurred_support[interior, None]
    active = weights > 0
    out = image.copy()
    out[roi][active] = np.clip(np.rint(crop + (adjusted - crop) * weights[:, :, None]), 0, 255)[active].astype(np.uint8)
    return out
