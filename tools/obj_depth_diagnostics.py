"""Save pixel-aligned, color-coded OBJ rendering diagnostics for the player."""

from pathlib import Path

import cv2
import numpy as np

from obj_occlusion_3d import visibility_gate


# BGR, near to far. Use fixed thresholds so adjacent frames are comparable.
DEPTH_COLORS = np.array([
    [0, 175, 255], [84, 225, 244], [133, 210, 52],
    [207, 188, 38], [248, 121, 124],
], dtype=np.uint8)


def depth_preview(depth, valid):
    image = np.zeros((*depth.shape, 3), dtype=np.uint8)
    image[valid] = DEPTH_COLORS[np.digitize(depth[valid], [10, 20, 40, 80])]
    return image


def save_diagnostic(out, stem, layer, image):
    directory = Path(out) / 'obj_diagnostics'
    directory.mkdir(exist_ok=True)
    target = directory / f'{stem}_{layer}.png'
    temporary = target.with_suffix('.tmp.png')
    if not cv2.imwrite(str(temporary), image):
        raise OSError(f'Unable to write OBJ diagnostic {layer} for {stem}')
    temporary.replace(target)


def write_diagnostics(out, stem, synthetic_depth, real_depth, foreground):
    valid_synthetic = np.isfinite(synthetic_depth) & (synthetic_depth > .05) & (synthetic_depth < 200.)
    save_diagnostic(out, stem, 'sim_depth', depth_preview(synthetic_depth, valid_synthetic))
    if real_depth is None:
        return

    save_diagnostic(out, stem, 'real_depth', depth_preview(real_depth, np.isfinite(real_depth) & (real_depth > .05)))
    save_diagnostic(out, stem, 'foreground', foreground.astype(bool).astype(np.uint8) * 255)
    permitted, unresolved = visibility_gate(
        synthetic_depth, real_depth, foreground, unknown_policy='retain_unverified',
    )
    overlap = valid_synthetic & foreground.astype(bool)
    decision = np.zeros((*synthetic_depth.shape, 3), dtype=np.uint8)
    decision[overlap & permitted] = (128, 210, 52)
    decision[overlap & ~permitted] = (100, 100, 244)
    decision[overlap & unresolved] = (71, 206, 250)
    save_diagnostic(out, stem, 'occlusion', decision)
