"""Clip-stable heuristic illumination. Not calibrated physical light recovery."""
from functools import lru_cache
import math
import os


def resolve_lighting(estimated, overrides=None, hdri_enabled=False):
    """Resolve a clip-stable, explicit preset; do not claim physical calibration."""
    requested = dict(overrides or {})
    result = dict(estimated or {})
    version = str(requested.get('version', 'v2')).lower()
    if os.environ.get('OBJ_LIGHTING_V1') == '1':
        version = 'v1'
    if version not in ('v1', 'v2'):
        raise ValueError('lighting.version must be v1 or v2')
    mode = requested.get('mode', result.get('mode', 'day'))
    night = mode == 'night'
    overcast = mode == 'overcast'
    defaults = dict(world_strength=.4 if night else .8,
                    sun_energy=0. if night else (2.8 if version == 'v2' else 1.2),
                    contact_energy=160. if night else (40. if version == 'v2' else 300.),
                    contact_size=7. if night or version == 'v1' else 2.5,
                    sun_angle=3.5 if version == 'v2' and not night else 25.,
                    sun_az=325. if version == 'v2' else 145.,
                    sun_el=58. if version == 'v2' else 38.,
                    sky_diffuse=.20, sky_glossy=.55, exposure=0., gamma=1.)
    if overcast:
        defaults.update(sun_energy=.28, sun_angle=30., contact_energy=0.)
    result.update(defaults)
    result.update(requested)
    result.update(version=version, mode=mode if night or overcast else 'day', resolved=True)
    limits = {'sun_energy': (0., 100.), 'contact_energy': (0., 100000.),
              'contact_size': (.01, 100.), 'sun_angle': (.01, 180.),
              'sun_az': (-3600., 3600.), 'sun_el': (-90., 90.),
              'world_strength': (0., 100.), 'sky_diffuse': (0., 100.),
              'sky_glossy': (0., 100.), 'exposure': (-20., 20.), 'gamma': (.01, 10.)}
    for key, (lo, hi) in limits.items():
        value = float(result[key])
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError('invalid lighting.%s' % key)
        result[key] = value
    # Night presets must not accidentally acquire a daylight sun.
    if night:
        result['sun_energy'] = 0.
    hdri_path = str(requested.get('hdri_path') or '/data/assets_global/HDRI/urban_street_01_1k.hdr')
    result['environment'] = ('constant' if night or overcast else 'hdri' if hdri_enabled and os.path.isfile(hdri_path)
                             else 'nishita' if version == 'v2' else 'constant')
    result['hdri_requested'] = bool(hdri_enabled)
    result['hdri_path'] = hdri_path if result['environment'] == 'hdri' else None
    result['preset_source'] = 'explicit_override' if requested else 'lighting_%s_preset' % version
    return result

def estimate_lighting(image):
    import cv2
    import numpy as np
    if image is None or image.ndim!=3:raise ValueError('无法读取光照参考图')
    h,w=image.shape[:2];small=cv2.resize(image,(320,180));gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    sky=gray[7:63,16:304];road=gray[90:144,48:272]
    sky_median=float(np.median(sky));sky_p90=float(np.percentile(sky,90));road_median=float(np.median(road))
    night=sky_median<105 and sky_p90<155 and road_median<160
    mode='night' if night else 'day'
    return {'schema':1,'mode':mode,'source':'first_frame_image_statistics','calibrated':False,
            'sky_median':sky_median,'sky_p90':sky_p90,'road_median':road_median,
            'world_strength':.4 if night else .8,'sun_energy':0. if night else 1.2,
            'contact_energy':160. if night else 300.,'exposure':0.,'gamma':1.,
            'preview_ambient':1.5 if night else 3.,'preview_sun':.7 if night else 3.}

@lru_cache(maxsize=64)
def from_file(path,mtime):
    import cv2
    return estimate_lighting(cv2.imread(path))
