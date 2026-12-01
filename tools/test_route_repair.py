import unittest,copy
from route_repair import repair
class RepairTests(unittest.TestCase):
 def test_preserves_routes_speeds_and_other_targets(self):
  placements=[dict(x=20.,y=0.,yaw=10,speed=8,route=[[20.,0.],[30.,2.],[40.,3.]]),dict(x=23.,y=0.,yaw=0,speed=9,route=[[23.,0.],[45.,0.]])];snapshot=copy.deepcopy(placements)
  def evaluate(group):
   return [dict(precheck=dict(collision_frames=int(i==1 and abs(p['y'])<.5),total=50),pair_conflicts=[]) for i,p in enumerate(group)]
  d=repair(placements,evaluate);self.assertIsNotNone(d['placements']);self.assertEqual(placements,snapshot);self.assertEqual(d['placements'][0],placements[0]);new=d['placements'][1];self.assertEqual(new['speed'],9);self.assertEqual(new['yaw'],0);self.assertAlmostEqual(new['route'][1][1]-new['route'][0][1],0);self.assertAlmostEqual(new['route'][1][0]-new['route'][0][0],22)
 def test_unresolvable_returns_no_silent_replacement(self):
  d=repair([dict(x=20.,y=0.,speed=0,yaw=0)],lambda g:[dict(precheck=dict(collision_frames=50,total=50),pair_conflicts=[])]);self.assertIsNone(d['placements'])
if __name__=='__main__':unittest.main()
