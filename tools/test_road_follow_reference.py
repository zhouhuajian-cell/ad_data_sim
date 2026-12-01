import copy
import unittest
import numpy as np
from smooth_track import plan_manual_tracks,ego_speed_profile


class RoadReferenceTests(unittest.TestCase):
    def scene(self, sign=1, rotate=0):
        stems=['%.3f'%(1000+i*.1) for i in range(50)]
        poses={};R=1900.;c,s=np.cos(rotate),np.sin(rotate);rotation=np.array([[c,-s],[s,c]])
        for i,stem in enumerate(stems):
            angle=sign*i*2./R;xy=np.array([R*np.sin(abs(angle)),sign*R*(1-np.cos(angle))]);yaw=angle+rotate
            pose=np.eye(4);pose[:2,:2]=[[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]];pose[:2,3]=rotation@xy;poses[stem]=pose
        planes={s:{'normal':[0,0,1],'offset':0} for s in stems};clouds={s:np.zeros((0,3)) for s in stems}
        return stems,poses,planes,clouds
    def plan(self,scene,placement):
        stems,poses,planes,clouds=scene
        return plan_manual_tracks(poses,stems,clouds,planes,[{'lwh':[2,1,1],'placement':placement}],strict=False)[0]
    def test_bend_no_longer_accumulates_fixed_heading_lateral_drift(self):
        scene=self.scene();s=scene[0][-1]
        p=dict(x=25.,y=0.,yaw=0.,speed=0.,speed_mode='relative')
        fixed=self.plan(scene,dict(p,route_reference='world'));road=self.plan(scene,dict(p,route_reference='road'))
        self.assertGreater(abs(fixed['lidar'][s]['y']),1.5)
        self.assertLess(abs(road['lidar'][s]['y']),.3)
        self.assertTrue(road['precheck']['ok'])
    def test_each_clip_recomputes_road_instead_of_copying_reference(self):
        p=dict(x=25.,y=0.,yaw=0.,speed=0.,speed_mode='relative',route_reference='road',route=[[25,0],[150,0]])
        before=copy.deepcopy(p)
        left=self.plan(self.scene(1),p);right=self.plan(self.scene(-1),p)
        a=left['track']['placement']['route'][-1][1];b=right['track']['placement']['route'][-1][1]
        self.assertGreater(a,1.);self.assertLess(b,-1.);self.assertEqual(p,before)
    def test_world_custom_route_is_not_replaced(self):
        p=dict(x=25.,y=0.,yaw=0.,speed=0.,speed_mode='relative',route_reference='world',route=[[25,0],[150,0]])
        plan=self.plan(self.scene(),p)
        self.assertEqual(plan['track']['placement']['route'],p['route'])
        self.assertTrue(all(abs(p[1])<1e-9 for p in plan['track']['positions'].values()))
    def test_initial_sensor_rotation_does_not_change_local_trajectory(self):
        p=dict(x=25.,y=1.,yaw=0.,speed=0.,speed_mode='relative',route_reference='road')
        a=self.plan(self.scene(),p);b=self.plan(self.scene(rotate=.7),p)
        for s in self.scene()[0]:
            np.testing.assert_allclose([a['lidar'][s]['x'],a['lidar'][s]['y']],[b['lidar'][s]['x'],b['lidar'][s]['y']],atol=.02)
    def test_stationary_clip_does_not_invent_road_shape(self):
        scene=self.scene();stems,poses,planes,clouds=scene;poses={s:np.eye(4) for s in stems}
        p=dict(x=25.,y=0.,yaw=0.,speed=0.,speed_mode='relative',route_reference='road')
        plan=self.plan((stems,poses,planes,clouds),p)
        self.assertEqual(plan['track']['route_diagnostics']['source'],'first_frame_heading_fallback')
        self.assertTrue(all(abs(q['x']-25)<1e-8 for q in plan['lidar'].values()))


if __name__=='__main__':unittest.main()
