import unittest
import numpy as np
from manual_route import sample_route, validate_route
from smooth_track import manual_ground_heights

class ManualRouteTests(unittest.TestCase):
    def test_ego_speed_matches_timestamps(self):
        from smooth_track import ego_speed_profile
        stems=[str(1000+i*.1) for i in range(30)];poses={}
        for i,s in enumerate(stems):
            p=np.eye(4);p[0,3]=i*2.;poses[s]=p
        self.assertTrue(np.allclose(ego_speed_profile(poses,stems),20.,atol=1e-6))
    def test_metric_motion_and_endpoint_stop(self):
        p={'x':20,'y':0,'route':[[20,0],[40,0],[60,10],[80,10]]}
        xy,yaw=sample_route(p,np.arange(0,100,.1))
        self.assertTrue(np.allclose(xy[0],[20,0]))
        self.assertTrue(np.allclose(xy[-1],[80,10]))
        self.assertLess(np.linalg.norm(np.diff(xy,axis=0),axis=1).max(),.101)
        self.assertLess(abs(np.diff(yaw)).max(),np.deg2rad(2))
        self.assertGreater(xy[:,1].max(),9.)
    def test_oncoming_route_changes_heading(self):
        xy,yaw=sample_route({'x':40,'y':3,'route':[[40,3],[10,3]]},[0,5,10])
        self.assertTrue(np.allclose(xy[:,0],[40,35,30]))
        self.assertTrue(np.allclose(abs(yaw),np.pi))
    def test_route_must_start_at_placement(self):
        with self.assertRaises(ValueError):validate_route({'x':10,'y':0,'route':[[20,0],[40,0]]})
    def test_planner_routes_and_render_heights_share_frames(self):
        from smooth_track import plan_manual_tracks
        stems=[str(1000+i*.1) for i in range(50)]
        poses={s:np.eye(4) for s in stems};planes={s:{'normal':[0,0,1],'offset':0} for s in stems}
        obstacles={s:np.zeros((0,3)) for s in stems}
        spec={'lwh':[2,1,1],'placement':{'x':20,'y':0,'yaw':0,'speed':8,'speed_mode':'absolute','route':[[20,0],[35,0],[55,10]]}}
        plan=plan_manual_tracks(poses,stems,obstacles,planes,[spec])[0]
        self.assertEqual(set(plan['ground_z']),set(stems))
        self.assertGreater(plan['lidar'][stems[-1]]['y'],5)
        self.assertTrue(plan['precheck']['ok'])
    def test_ground_smoothed_in_world_frame(self):
        stems=[str(i) for i in range(50)];poses={};local={};planes={}
        for i,s in enumerate(stems):
            m=np.eye(4);m[2,3]=.01*i;poses[s]=m;local[s]={'x':20,'y':0}
            z=-m[2,3]+(.2 if i==20 else 0)
            planes[s]={'normal':[0,0,1],'offset':-z}
        heights=manual_ground_heights(poses,stems,local,planes)
        world=[heights[s]+poses[s][2,3] for s in stems]
        self.assertLess(np.max(np.abs(world)),1e-8)
if __name__=='__main__':unittest.main()
