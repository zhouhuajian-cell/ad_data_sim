import unittest,numpy as np
from ego_pose_quality import startup_anomaly,reverse_agreement
class QualityTests(unittest.TestCase):
    def fixtures(self):
        stems=[str(1000+i*.1) for i in range(50)];good={};bad={}
        for i,s in enumerate(stems):
            good[s]=np.eye(4);good[s][0,3]=i*2
            bad[s]=np.eye(4);bad[s][0,3]=max(0,i-8)*2
        return stems,good,bad
    def test_startup_lock_detected(self):
        s,g,b=self.fixtures();self.assertTrue(startup_anomaly(b,s));self.assertFalse(startup_anomaly(g,s));self.assertTrue(reverse_agreement(b,g,s)[0])
    def test_wrong_reverse_direction_rejected(self):
        s,g,b=self.fixtures()
        for p in g.values():p[0,3]*=-1
        self.assertFalse(reverse_agreement(b,g,s)[0])
    def test_stopped_clip_not_repaired(self):
        s,g,b=self.fixtures()
        for p in g.values():p[0,3]=0
        self.assertFalse(startup_anomaly(g,s))
if __name__=='__main__':unittest.main()
