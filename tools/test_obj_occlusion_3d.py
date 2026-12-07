import unittest
import numpy as np

from obj_occlusion_3d import foreground_depth, project_lidar, composite


class OcclusionTests(unittest.TestCase):
    def test_review_unknown_depth_preserves_body_and_reports_uncertainty(self):
        from obj_daylight_post import visible_body_alpha
        bg=np.zeros((3,3,3),np.uint8);fg=np.full((3,3,4),255,np.uint8)
        z=np.full((3,3),20.,np.float32);rd=np.full((3,3),np.nan,np.float32)
        mask=np.ones((3,3),bool)
        out,stats=composite(bg,fg,z,rd,mask,unknown_policy='retain_unverified')
        alpha=visible_body_alpha(fg,z,rd,mask,unknown_policy='retain_unverified')
        self.assertTrue((out==255).all());self.assertTrue((alpha==255).all())
        self.assertFalse(stats['occlusion_verified'])
        self.assertEqual(stats['unverified_visible_pixels'],9)
        self.assertEqual(stats['unknown_foreground_hidden'],0)

    def test_review_mode_still_obeys_measured_occluders(self):
        from obj_daylight_post import visible_body_alpha
        bg=np.zeros((3,3,3),np.uint8);fg=np.full((3,3,4),255,np.uint8)
        z=np.full((3,3),20.,np.float32);rd=np.full((3,3),10.,np.float32)
        mask=np.ones((3,3),bool);rd[1,1]=30.
        out,stats=composite(bg,fg,z,rd,mask,unknown_policy='retain_unverified')
        alpha=visible_body_alpha(fg,z,rd,mask,unknown_policy='retain_unverified')
        self.assertEqual(out[0,0,0],0);self.assertEqual(out[1,1,0],255)
        self.assertTrue(np.array_equal(out[:,:,0],alpha))
        self.assertTrue(stats['occlusion_verified'])

    def test_unknown_foreground_is_hidden(self):
        bg = np.zeros((3, 3, 3), np.uint8)
        fg = np.full((3, 3, 4), 255, np.uint8)
        z = np.full((3, 3), 10., np.float32)
        real = np.full((3, 3), np.nan, np.float32)
        mask = np.zeros((3, 3), bool)
        mask[1, 1] = True
        out, stats = composite(bg, fg, z, real, mask)
        self.assertEqual(int(out[1, 1, 0]), 0)
        self.assertEqual(int(out[0, 0, 0]), 255)
        self.assertEqual(stats['unknown_foreground_hidden'], 1)

    def test_projection_keeps_nearest(self):
        K = np.array([[10., 0., 5.], [0., 10., 5.], [0., 0., 1.]])
        xyz = np.array([[0., 0., 10.], [0., 0., 4.]])
        d = project_lidar(xyz, K, np.eye(3), np.zeros(3), (11, 11))
        self.assertEqual(float(d[5, 5]), 4.)

    def test_fill_stays_local_and_inside_mask(self):
        K = np.array([[10., 0., 5.], [0., 10., 5.], [0., 0., 1.]])
        mask = np.zeros((11, 11), bool)
        mask[4:7, 4:7] = True
        d, stat = foreground_depth(np.array([[0., 0., 5.]]), K,
                                   np.eye(3), np.zeros(3), mask, 2)
        self.assertTrue(np.isfinite(d[4:7, 4:7]).all())
        self.assertFalse(np.isfinite(d[0, 0]))
        self.assertEqual(stat["samples"], 1)

    def test_coherent_sparse_far_surface_fills_bounded_mask(self):
        K=np.array([[100.,0.,25.],[0.,100.,25.],[0.,0.,1.]])
        mask=np.zeros((51,51),bool);mask[10:40,10:40]=True
        xyz=np.array([[-10.,-10.,100.],[-9.,-10.,100.],[-8.,-10.,100.]])
        old,_=foreground_depth(xyz,K,np.eye(3),np.zeros(3),mask,6,False)
        new,stats=foreground_depth(xyz,K,np.eye(3),np.zeros(3),mask,6,True)
        self.assertGreater(np.isfinite(new).sum(),np.isfinite(old).sum())
        self.assertGreater(stats['extended_pixels'],0)
        self.assertFalse(np.isfinite(new[0,0]))
        bg=np.zeros((51,51,3),np.uint8);fg=np.full((51,51,4),255,np.uint8)
        comp,_=composite(bg,fg,np.full((51,51),80.,np.float32),new,mask)
        self.assertEqual(comp[25,25,0],255)

    def test_mixed_depth_and_separate_objects_do_not_extend(self):
        K=np.array([[100.,0.,25.],[0.,100.,25.],[0.,0.,1.]])
        mask=np.zeros((51,51),bool);mask[10:40,10:40]=True;mask[1:5,1:5]=True
        xyz=np.array([[-10.,-10.,100.],[-.9,-1.,10.],[-8.,-10.,100.]])
        d,stats=foreground_depth(xyz,K,np.eye(3),np.zeros(3),mask)
        self.assertEqual(stats['extended_pixels'],0)
        self.assertFalse(np.isfinite(d[2,2]))

    def test_extended_close_real_vehicle_still_occludes(self):
        K=np.array([[100.,0.,25.],[0.,100.,25.],[0.,0.,1.]])
        mask=np.zeros((51,51),bool);mask[10:40,10:40]=True
        xyz=np.array([[-1.,-1.,10.],[-.9,-1.,10.],[-.8,-1.,10.]])
        depth,_=foreground_depth(xyz,K,np.eye(3),np.zeros(3),mask)
        bg=np.zeros((51,51,3),np.uint8);fg=np.full((51,51,4),255,np.uint8)
        comp,_=composite(bg,fg,np.full((51,51),80.,np.float32),depth,mask)
        self.assertEqual(comp[25,25,0],0)

    def test_temporal_support_needs_current_far_evidence(self):
        K=np.array([[100.,0.,25.],[0.,100.,25.],[0.,0.,1.]])
        mask=np.zeros((51,51),bool);mask[10:40,10:40]=True
        current=np.array([[-20.,-20.,200.],[-18.,-20.,200.]])
        prior=np.array([[-16.,-20.,198.],[-10.,-10.,198.]])
        d,stats=foreground_depth(current,K,np.eye(3),np.zeros(3),mask,
                                 previous_xyz=prior,previous_to_current=np.eye(4))
        self.assertGreater(stats['temporal_samples'],0)
        self.assertTrue(np.isfinite(d[25,25]))
        _,stats=foreground_depth(current[:1],K,np.eye(3),np.zeros(3),mask,
                                 previous_xyz=prior,previous_to_current=np.eye(4))
        self.assertEqual(stats['temporal_samples'],0)
        _,stats=foreground_depth(current*.1,K,np.eye(3),np.zeros(3),mask,
                                 previous_xyz=prior*.1,previous_to_current=np.eye(4))
        self.assertEqual(stats['temporal_samples'],0)


if __name__ == "__main__":
    unittest.main()
