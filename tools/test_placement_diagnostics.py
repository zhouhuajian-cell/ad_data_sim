import unittest,math
import numpy as np
from cloud_collision import check_placement_cloud
from smooth_track import manual_ground_heights,world_to_lidar
class PlacementDiagnosticsTests(unittest.TestCase):
 def test_clearance_is_warning_core_is_blocking(self):
  p={'normal':[0,0,1],'offset':0};v={'x':20,'y':0,'size':[4,2,2],'yaw':0}
  edge=np.tile([20,1.2,1.],(30,1));ok,d=check_placement_cloud(edge,v,p);self.assertTrue(ok);self.assertEqual(d['severity'],'clearance_warning')
  core=np.tile([20,0,1.],(30,1));ok,d=check_placement_cloud(core,v,p);self.assertFalse(ok);self.assertEqual(d['n_points_in_box'],30);self.assertEqual(d['centroid_lidar'],[20.,0.,1.])
  ok,d=check_placement_cloud(core[:3],v,p);self.assertTrue(ok)
 def test_height_preserves_world_xy_under_roll_pitch(self):
  poses={};local={};planes={};positions={};stems=[str(1000+i*.1) for i in range(20)]
  for i,s in enumerate(stems):
   angle=.08*math.sin(i*.3);r=np.array([[math.cos(angle),0,math.sin(angle)],[0,1,0],[-math.sin(angle),0,math.cos(angle)]]);T=np.eye(4);T[:3,:3]=r;T[:3,3]=[i,0,0];poses[s]=T;positions[s]=(30+i,2,0);planes[s]={'normal':r.T@np.array([0,0,1.]),'offset':1.5}
  local=world_to_lidar({'positions':positions},poses,stems);heights=manual_ground_heights(poses,stems,local,planes,world_positions=positions)
  for s in stems:
   q=poses[s]@np.array([local[s]['x'],local[s]['y'],heights[s],1]);self.assertTrue(np.allclose(q[:2],positions[s][:2],atol=1e-9))
if __name__=='__main__':unittest.main()
