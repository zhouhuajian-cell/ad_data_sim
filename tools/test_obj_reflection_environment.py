import unittest
import numpy as np
from obj_reflection_environment import blender_environment_directions, build_reflection_environment

class ReflectionEnvironmentTests(unittest.TestCase):
    def test_blender_longitude_axes_match_render_probe(self):
        d=blender_environment_directions(256);row=64
        self.assertGreater(d[row,128,0],.99)
        self.assertGreater(d[row,64,1],.99)
        self.assertLess(d[row,192,1],-.99)
        self.assertTrue(np.allclose(np.linalg.norm(d,axis=2),1,atol=1e-6))

    def test_masked_red_foreground_does_not_enter_probe(self):
        bg=np.full((360,640,3),150,np.uint8);mask=np.zeros((360,640),bool)
        bg[135:230,260:380]=(0,0,255);mask[135:230,260:380]=True
        K=np.array([[400,0,320],[0,400,180],[0,0,1.]])
        R=np.array([[0,-1,0],[0,0,-1],[1,0,0.]])
        im,meta=build_reflection_environment(bg,K,R,[0,1.6,0],mask,np.ones((64,128,3),np.float32),[20,0,.9],0,width=128)
        self.assertTrue(np.isfinite(im).all());self.assertTrue(np.allclose(im[:,:,0],im[:,:,1],atol=1e-5));self.assertFalse(meta['physical_HDR_recovered']);self.assertFalse(meta['diffuse_illumination_changed'])

    def test_missing_evidence_does_not_silently_generate_probe(self):
        bg=np.zeros((100,100,3),np.uint8)
        with self.assertRaises(ValueError):build_reflection_environment(bg,np.eye(3),np.eye(3),[0,0,0],np.zeros((100,100),bool),np.ones((32,64,3)),[1,0,1],width=64)

if __name__=='__main__':unittest.main()
