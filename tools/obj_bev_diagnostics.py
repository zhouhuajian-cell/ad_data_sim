"""Single-frame LiDAR and camera evidence for OBJ scene inspection."""

import cv2
import numpy as np

from lidar_depth_core import project_points
from obj_depth_diagnostics import save_diagnostic


FORWARD, LATERAL, CELL = 60, 15, .5
ROWS, COLS = int(FORWARD / CELL), int(2 * LATERAL / CELL)
PIXELS_PER_CELL = 4
GRID_W, GRID_H = COLS * PIXELS_PER_CELL, ROWS * PIXELS_PER_CELL
UNKNOWN, FREE, OCCUPIED, NON_ROAD = (67, 56, 48), (109, 183, 47), (91, 98, 236), (60, 148, 233)
POINT_COLORS = np.array([(223, 183, 55), (62, 215, 246), (91, 98, 236), (226, 136, 189)], np.uint8)
EGO_COLOR, SIM_COLOR, REAL_COLOR = (255, 175, 72), (242, 142, 250), (178, 187, 255)


def grid_xy(xy, scale):
    return np.column_stack(((LATERAL - xy[:, 1]) * scale,
                            (FORWARD - xy[:, 0]) * scale))


def draw_actor_tags(canvas, tags):
    placed = []
    for anchor, name, color in sorted(tags, key=lambda t: t[2] != SIM_COLOR):
        (width, height), baseline = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, .34, 1)
        tag_w, tag_h = width + 6, height + baseline + 3
        for dy in (0, -15, 15, -30, 30, -45, 45):
            for offset in (4, -tag_w - 4):
                left = int(np.clip(anchor[0] + offset, 39, 38 + GRID_W - 1 - tag_w))
                top = int(np.clip(anchor[1] - tag_h + dy, 21, 19 + GRID_H - tag_h))
                right, bottom = left + tag_w, top + tag_h
                if any(left < x2 + 2 and right + 2 > x1 and top < y2 + 2 and bottom + 2 > y1
                       for x1, y1, x2, y2 in placed):
                    continue
                placed.append((left, top, right, bottom))
                join = (int(np.clip(anchor[0], left, right)), int(np.clip(anchor[1], top, bottom)))
                cv2.line(canvas, anchor, join, color, 1, cv2.LINE_AA)
                cv2.rectangle(canvas, (left, top), (right, bottom), (24, 20, 16), -1)
                cv2.putText(canvas, name, (left+3, top+height+1), cv2.FONT_HERSHEY_SIMPLEX, .34, color, 1, cv2.LINE_AA)
                break
            else:
                continue
            break


def bev_canvas(grid, actors, points=None, colors=None):
    grid = cv2.resize(grid, (GRID_W, GRID_H), interpolation=cv2.INTER_NEAREST)
    for forward in range(0, FORWARD + 1, 10):
        y = min(GRID_H - 1, int((FORWARD - forward) / CELL * PIXELS_PER_CELL))
        grid[y] = (94, 85, 75)
    grid[:, GRID_W // 2] = (94, 85, 75)
    if points is not None:
        pixels = np.clip(grid_xy(points, PIXELS_PER_CELL / CELL).astype(int), [0, 0], [GRID_W - 1, GRID_H - 1])
        grid[pixels[:, 1], pixels[:, 0]] = colors

    canvas = cv2.copyMakeBorder(grid, 20, 24, 38, 14, cv2.BORDER_CONSTANT, value=(26, 21, 17))
    for forward in range(0, FORWARD + 1, 10):
        y = min(GRID_H - 1, int((FORWARD - forward) / CELL * PIXELS_PER_CELL)) + 20
        cv2.putText(canvas, f'{forward}m', (4, y + 4), cv2.FONT_HERSHEY_SIMPLEX, .35, (215, 220, 227), 1, cv2.LINE_AA)
    for x, label in ((38, 'L 15m'), (38 + GRID_W // 2 - 12, 'EGO'), (38 + GRID_W - 35, 'R 15m')):
        cv2.putText(canvas, label, (x, GRID_H + 36), cv2.FONT_HERSHEY_SIMPLEX, .35, (215, 220, 227), 1, cv2.LINE_AA)
    tags = []
    for footprint, name, color in actors:
        polygon = np.rint(grid_xy(footprint, PIXELS_PER_CELL / CELL)).astype(np.int32) + [38, 20]
        center = polygon.mean(axis=0).astype(int)
        if not (38 <= center[0] < 38 + GRID_W and 20 <= center[1] < 20 + GRID_H):
            continue
        clipped = np.clip(polygon, [38, 20], [38 + GRID_W - 1, 20 + GRID_H - 1]).astype(np.int32)
        cv2.polylines(canvas, [clipped], True, color, 1, cv2.LINE_AA)
        tags.append(((int(center[0]), int(clipped[:, 1].min())), name, color))
    draw_actor_tags(canvas, tags)
    origin = (38 + GRID_W // 2, 20 + GRID_H - 3)
    cv2.fillConvexPoly(canvas, np.array([[origin[0], origin[1]-13],
                                       [origin[0]-6, origin[1]], [origin[0]+6, origin[1]]], np.int32), EGO_COLOR)
    return canvas


def box_footprint(x, y, length, width, yaw):
    if not np.isfinite((x, y, length, width, yaw)).all() or min(length, width) <= .1:
        return None
    corners = np.array([[-length, -width], [-length, width], [length, width], [length, -width]]) * .5
    c, s = np.cos(yaw), np.sin(yaw)
    return corners @ np.array([[c, s], [-s, c]]) + [x, y]


def scene_actors(labels, synthetic):
    real, simulated = [], []
    for index, label in enumerate(labels, 1):
        kind = str(label.get('kind') or '').strip()
        track = str(label.get('tracking_id') or index).strip()
        if (label.get('delete') or label.get('source') == 'synthetic' or
                kind.lower().startswith('synthetic') or track.lower().startswith('synthetic_')):
            continue
        footprint = box_footprint(*(float(label.get(k) or 0) for k in ('Wx', 'Wy', 'L', 'W', 'yaw')))
        if footprint is not None:
            suffix = ' ' + kind[:10] if kind.isascii() and kind else ''
            real.append((footprint, 'OBS ' + track[-10:] + suffix, REAL_COLOR))
    for index, actor in enumerate(synthetic, 1):
        length, width = actor['size'][:2]
        footprint = box_footprint(actor['x'], actor['y'], float(length), float(width), np.deg2rad(actor['yaw']))
        if footprint is not None:
            kind = str(actor.get('class') or '')
            simulated.append((footprint, f'SIM {index} {kind[:10]}'.rstrip(), SIM_COLOR))
    return real, simulated


def occupied_cells(real_actors):
    occupied = np.zeros((ROWS, COLS), np.uint8)
    for footprint, _, _ in real_actors:
        polygon = np.floor(grid_xy(footprint, 1 / CELL)).astype(np.int32)
        cv2.fillConvexPoly(occupied, polygon, 1)
    return occupied.astype(bool)


def write_bev_diagnostics(out, stem, image, xyz, plane, K, R, t, labels, surface, foreground, synthetic=()):
    if xyz is None:
        return
    local = np.isfinite(xyz).all(axis=1) & (xyz[:, 0] > 0) & (xyz[:, 0] < FORWARD) & (np.abs(xyz[:, 1]) < LATERAL)
    points = xyz[local]
    height = None
    if plane is not None:
        normal = np.asarray(plane['normal'])
        height = (points @ normal + plane['offset']) * (1 if normal[2] >= 0 else -1)
    colors = (POINT_COLORS[np.digitize(height, [.18, .6, 2.8])] if height is not None
              else np.full((len(points), 3), 180, np.uint8))
    draw_order = np.argsort(height) if height is not None else np.arange(len(points))
    background = np.full((ROWS, COLS, 3), (26, 21, 17), np.uint8)
    real, simulated = scene_actors(labels, synthetic)
    actors = real + simulated
    save_diagnostic(out, stem, 'lidar_bev', bev_canvas(background, actors, points[draw_order, :2], colors[draw_order]))

    h, w = image.shape[:2]
    uv, z, forward = project_points(points, K, R, t)
    projected = np.flatnonzero(forward & (uv[:, 0] >= 0) & (uv[:, 0] < w - .5) &
                               (uv[:, 1] >= 0) & (uv[:, 1] < h - .5))
    uv = uv[projected]
    u, v = np.rint(uv).astype(int).T
    scale = min(1., 1280. / w)
    camera = (cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) * .64).astype(np.uint8)
    px = np.clip(np.rint(uv * scale).astype(int), [0, 0], [camera.shape[1] - 1, camera.shape[0] - 1])
    near_order = np.argsort(z[projected])
    _, first = np.unique(px[near_order, 1] * camera.shape[1] + px[near_order, 0], return_index=True)
    near = near_order[first]
    camera[px[near, 1], px[near, 0]] = colors[projected[near]]
    save_diagnostic(out, stem, 'lidar_image', camera)

    cells = np.floor(grid_xy(points[:, :2], 1 / CELL)).astype(int)
    cells = np.clip(cells, [0, 0], [COLS - 1, ROWS - 1])
    flat = cells[:, 1] * COLS + cells[:, 0]

    def counts(indices):
        return np.bincount(flat[indices], minlength=ROWS * COLS).reshape(ROWS, COLS)

    returns = counts((height > .22) & (height < 2.8)) if height is not None else np.zeros((ROWS, COLS), int)
    occupied = (returns >= 2) | occupied_cells(real)
    occupancy = np.full((ROWS, COLS, 3), UNKNOWN, np.uint8)
    occupancy[occupied] = OCCUPIED
    save_diagnostic(out, stem, 'occupancy', bev_canvas(occupancy, actors))

    if height is None or surface is None:
        return
    nearest = np.full((h, w), 1e6, np.float32)
    np.minimum.at(nearest, (v, u), z[projected])
    nearest = cv2.erode(nearest, np.ones((3, 3), np.uint8))
    visible = ((np.abs(height[projected]) < .18) &
               (z[projected] <= nearest[v, u] + .8 + .03 * z[projected]))
    if foreground is not None:
        visible &= ~foreground[v, u].astype(bool)
    road = counts(projected[visible & (surface[v, u] == 1)])
    off_road = counts(projected[visible & (surface[v, u] == 2)])
    drivable = np.full_like(occupancy, UNKNOWN)
    drivable[(road >= 2) & (off_road == 0) & (returns == 0)] = FREE
    drivable[(off_road >= 2) & (road == 0)] = NON_ROAD
    drivable[occupied] = OCCUPIED
    save_diagnostic(out, stem, 'drivable', bev_canvas(drivable, actors))
