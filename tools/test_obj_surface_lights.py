import unittest
import numpy as np
from obj_surface_lights import add_lamp_glow, profiles


class LampTests(unittest.TestCase):
    def test_occluded_lamp_never_glows(self):
        # Camera looks towards the tail (-X); place its projected emitter at (50,50).
        k=np.array([[100.,0,50],[0,100,50],[0,0,1.]])
        r=np.array([[0,1,0],[0,0,-1],[1,0,0.]])
        profile=profiles()['ext_b15836f0229c'];tail=profile['regions'][1]['center']
        v={'uid':'ext_b15836f0229c','x':10.,'y':0.,'z':0.,'yaw':0.}
        t=np.array([0.,tail[2],0.]);fg=np.zeros((100,100,4),np.uint8);fg[49:52,49:52]=[5,10,220,255]
        bg=np.full((100,100,3),30,np.uint8);valid=np.ones((100,100),bool)
        hidden=add_lamp_glow(bg,fg,np.zeros_like(valid),valid,[v],k,r,t)
        self.assertTrue(np.array_equal(hidden,bg))
        visible=add_lamp_glow(bg,fg,valid,valid,[v],k,r,t)
        self.assertGreater(int(visible[:,:,2].max()),30)
        self.assertTrue(np.array_equal(visible[:20],bg[:20]))

if __name__=='__main__':unittest.main()
