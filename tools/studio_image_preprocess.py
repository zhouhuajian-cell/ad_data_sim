"""Conservative, deterministic preparation of image-to-3D input."""
import cv2
import numpy as np
from PIL import Image


def prepare_image(image):
    """Return an RGBA image and diagnostics; never remove small components.

    Existing transparency is retained. For opaque images only an almost-pure
    white border connected to the image boundary can be removed. This cannot
    reliably separate a white subject touching a white background.
    """
    arr = np.array(image.convert('RGBA'), dtype=np.uint8, copy=True)
    h, w = arr.shape[:2]
    alpha = arr[:, :, 3]
    meta = {'mode': 'unchanged', 'warnings': [], 'removed_pixels': 0}
    if np.any(alpha < 255):
        # Preserve all nonzero alpha values and foreground colors exactly.
        arr[alpha == 0, :3] = 0
        meta['mode'] = 'existing_alpha'
        if not np.any(alpha == 0):
            meta['warnings'].append('透明通道没有完全透明的背景，请检查是否为半透明整图。')
        return Image.fromarray(arr, 'RGBA'), meta

    rgb = arr[:, :, :3]
    high = rgb.max(axis=2).astype(np.int16)
    low = rgb.min(axis=2).astype(np.int16)
    white = (low >= 250) & ((high - low) <= 4)
    border = np.r_[white[0], white[-1], white[:, 0], white[:, -1]]
    corners = (white[0, 0] and white[0, -1] and white[-1, 0] and white[-1, -1])
    if not corners or float(border.mean()) < .90:
        meta['warnings'].append('未确认近纯白背景；保留原图，请检查背景是否影响建模。')
        return Image.fromarray(arr, 'RGBA'), meta
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), 8)
    border_ids = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    border_ids = border_ids[border_ids != 0]
    background = np.isin(labels, border_ids)
    removed = int(background.sum())
    fraction = removed / float(h * w)
    if fraction < .20 or fraction > .985:
        meta['warnings'].append('背景与主体区分不可靠，保留原图；请提供透明背景图片。')
        return Image.fromarray(arr, 'RGBA'), meta
    # If a non-white subject touches the image boundary it may have been cropped.
    nonwhite_boundary = np.r_[~white[0], ~white[-1], ~white[:, 0], ~white[:, -1]]
    if int(nonwhite_boundary.sum()) > max(4, int(len(nonwhite_boundary) * .01)):
        meta['warnings'].append('主体可能接触图片边缘，未自动去底；建议提供完整透明背景图。')
        return Image.fromarray(arr, 'RGBA'), meta
    arr[background, 3] = 0
    arr[background, :3] = 0
    meta.update(mode='white_background', removed_pixels=removed)
    meta['warnings'].append('已按边缘近纯白区域去底；白色主体与背景相连时可能缺失，请检查预处理结果。')
    return Image.fromarray(arr, 'RGBA'), meta
