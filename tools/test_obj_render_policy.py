import unittest
from obj_render_policy import footprint_is_blocking as blocked
class PolicyTests(unittest.TestCase):
 def test_validated_3d_track_survives_area_threshold(self):
  self.assertFalse(blocked('manual_world',True,True,False,'too_small'));self.assertFalse(blocked('manual_world',True,True,False,'off_road 0.97'))
 def test_geometry_and_unverified_gates_remain(self):
  for reason in ['behind_camera','out_of_frame']:
   self.assertTrue(blocked('manual_world',True,True,False,reason))
  self.assertTrue(blocked('random',True,True,False,'too_small'));self.assertTrue(blocked('manual_world',False,True,False,'too_small'));self.assertTrue(blocked('manual_world',True,False,False,'too_small'))
if __name__=='__main__':unittest.main()
