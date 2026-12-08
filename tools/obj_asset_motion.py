"""Asset class policy shared by placement, preview and production rendering."""

STATIC_CLASSES = frozenset({
    'cone', 'traffic_cone', 'barrier', 'road_barrier', 'concrete_barrier',
    'bollard', 'traffic_sign', 'traffic_light', 'tyre', 'tire', 'old_tyre',
    'debris', 'roadblock', 'static_obstacle', 'drum', 'fence', 'gate',
    'pallet', 'trashcan', 'water_barrier',
})
def asset_motion_group(asset_class):
    key = str(asset_class or '').strip().lower().replace('-', '_').replace(' ', '_')
    return 'static' if key in STATIC_CLASSES else 'dynamic'


def stationary_placement(placement):
    fixed = dict(placement, speed=0.0, speed_mode='absolute', route_reference='world')
    fixed.pop('route', None)
    return fixed
