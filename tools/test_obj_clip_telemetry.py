import unittest,numpy as np
from obj_clip_telemetry import real_speed_profiles,track_speeds
class TelemetryTests(unittest.TestCase):
    def test_real_speed_removes_ego_motion(self):
        stems=[str(1000+i*.1) for i in range(10)];poses={};labels={}
        for i,s in enumerate(stems):
            p=np.eye(4);p[0,3]=i*2;poses[s]=p
            labels[s]=[{'parent':'Vehicle','tracking_id':'1','Wx':30-i*2,'Wy':0,'Wz':0},{'parent':'Vehicle','tracking_id':'2','Wx':40,'Wy':0,'Wz':0}]
        speed=real_speed_profiles(poses,stems,labels)
        self.assertTrue(np.allclose(speed[('Vehicle','1')],0))
        self.assertTrue(np.allclose(speed[('Vehicle','2')],20))
    def test_gaps_are_unknown_not_zero(self):
        self.assertEqual(track_speeds(['0','1','2'],[[0,0],None,[10,0]]),[None,None,None])
    def test_duplicate_ids_do_not_create_a_fake_track(self):
        stems=['0','1'];poses={s:np.eye(4) for s in stems};labels={s:[{'parent':'Vehicle','tracking_id':'1','Wx':1,'Wy':0,'Wz':0},{'parent':'Vehicle','tracking_id':'1','Wx':30,'Wy':0,'Wz':0}] for s in stems}
        self.assertEqual(real_speed_profiles(poses,stems,labels)[('Vehicle','1')],[None,None])
if __name__=='__main__':unittest.main()
