import unittest
import numpy as np
from obj_scene_lighting import estimate_lighting
class LightingTests(unittest.TestCase):
 def test_dark_clip_stable_and_no_daylight(self):
  image=np.full((1080,1920,3),70,np.uint8);image[500:900]=110
  d=estimate_lighting(image);self.assertEqual(d['mode'],'night');self.assertEqual(d['sun_energy'],0);self.assertLess(d['world_strength'],.8);self.assertFalse(d['calibrated'])
 def test_bright_scene_is_day(self):
  d=estimate_lighting(np.full((1080,1920,3),180,np.uint8));self.assertEqual(d['mode'],'day');self.assertGreater(d['sun_energy'],0)
if __name__=='__main__':unittest.main()
