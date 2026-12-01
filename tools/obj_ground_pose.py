"""One ground-aligned rigid pose for the renderer, preview and cuboid labels."""
import numpy as np


def ground_rotation(yaw, normal):
    n = np.asarray(normal, dtype=float)
    if n.shape != (3,) or not np.isfinite(n).all() or np.linalg.norm(n) < 1e-8:
        raise ValueError('invalid ground normal')
    n = n / np.linalg.norm(n)
    if n[2] < 0:
        n = -n
    forward = np.array([np.cos(yaw), np.sin(yaw), 0.])
    forward -= n * np.dot(n, forward)
    forward /= np.linalg.norm(forward)
    return np.column_stack((forward, np.cross(n, forward), n))


def box_corners(base, size, rotation):
    length, width, height = size
    local = np.array([[x, y, z] for z in (0., height)
                      for x, y in ((-length/2, -width/2), (length/2, -width/2),
                                   (length/2, width/2), (-length/2, width/2))])
    return local @ np.asarray(rotation).T + np.asarray(base)
