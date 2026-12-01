import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from obj_ground_pose import ground_rotation, box_corners
from smooth_track import manual_ground_heights, world_to_lidar


class GroundPoseTests(unittest.TestCase):
    def test_all_contact_corners_lie_on_sloped_road(self):
        n = np.array([.04, -.025, 1.]);n /= np.linalg.norm(n)
        for yaw in np.linspace(-np.pi,np.pi,17):
            r = ground_rotation(yaw,n)
            self.assertTrue(np.allclose(r.T@r,np.eye(3),atol=1e-12))
            self.assertAlmostEqual(np.linalg.det(r),1.)
            corners=box_corners([25.,2.,-1.5],[5.,2.,2.7],r)
            self.assertTrue(np.allclose((corners[:4]-[25.,2.,-1.5])@n,0.,atol=1e-12))
            self.assertTrue(np.allclose((corners[4:]-[25.,2.,-1.5])@n,2.7,atol=1e-12))

    def test_world_surface_stays_fixed_under_ego_pitch_and_roll(self):
        stems=[str(1000+i*.1) for i in range(30)];poses={};planes={};positions={}
        n=np.array([.03,-.02,1.]);n/=np.linalg.norm(n)
        xx,yy=np.meshgrid(np.linspace(10,60,81),np.linspace(-4,4,25))
        cloud=np.c_[xx.ravel(),yy.ravel(),(-.03*xx+.02*yy-1.5).ravel()]
        planes['_world_ground_chunks']=[cloud]
        for i,s in enumerate(stems):
            m=np.eye(4);m[:3,:3]=Rotation.from_euler('xyz',[.03*np.sin(i),.025*(np.cos(i*.7)-1),.005*i]).as_matrix();m[:3,3]=[i*.5,0,0]
            poses[s]=m;planes[s]={'normal':m[:3,:3].T@n,'offset':float(n@m[:3,3]+1.5*n[2])};positions[s]=(30+i*.2,1.,0.)
        local=world_to_lidar({'positions':positions},poses,stems)
        heights,d=manual_ground_heights(poses,stems,local,planes,True,positions)
        for s in stems:
            world=poses[s]@np.r_[local[s]['x'],local[s]['y'],heights[s],1.]
            self.assertLess(abs(float(n@world[:3])+1.5*n[2]),.01)
            self.assertTrue(np.allclose(poses[s][:3,:3]@d['normals_lidar'][s],n,atol=1e-10))

if __name__=='__main__':unittest.main()
