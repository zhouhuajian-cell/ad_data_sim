"""Clip-stable heuristic illumination. Not calibrated physical light recovery."""
from functools import lru_cache
import cv2
import numpy as np

def estimate_lighting(image):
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
    return estimate_lighting(cv2.imread(path))
