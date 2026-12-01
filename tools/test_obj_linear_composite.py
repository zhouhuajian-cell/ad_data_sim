import unittest
import numpy as np
from obj_linear_composite import composite_linear,srgb_to_linear,linear_to_srgb


class LinearCompositeTests(unittest.TestCase):
    def test_transfer_roundtrip(self):
        x=np.arange(256,dtype=np.float32)/255
        self.assertTrue(np.allclose(linear_to_srgb(srgb_to_linear(x)),x,atol=2e-7))

    def test_half_coverage_is_not_darkened_twice(self):
        bg=np.zeros((1,1,3),np.uint8);fg=np.full((1,1,4),65535,np.uint16);fg[:,:,3]=32768
        out,_=composite_linear(bg,fg,np.ones((1,1,3)))
        self.assertGreater(int(out[0,0,0]),48000)
        self.assertLess(int(out[0,0,0]),48500)

    def test_background_and_unknown_occluder_preserved(self):
        bg=np.array([[[20,50,170],[255,0,90]]],np.uint8)
        fg=np.full((1,2,4),65535,np.uint16)
        out,_=composite_linear(bg,fg,np.full((1,2,3),.5),np.zeros((1,2),bool))
        self.assertTrue(np.array_equal(out,bg.astype(np.uint16)*257))

    def test_shadow_multiplies_linear_light_once(self):
        bg=np.full((1,1,3),128,np.uint8);fg=np.zeros((1,1,4),np.uint16)
        out,_=composite_linear(bg,fg,np.full((1,1,3),.5))
        expected=linear_to_srgb(srgb_to_linear(128/255)*.5)*65535
        self.assertLess(abs(int(out[0,0,0])-float(expected)),1)

if __name__=='__main__':unittest.main()
