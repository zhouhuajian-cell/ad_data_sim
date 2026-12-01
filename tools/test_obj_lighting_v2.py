import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from obj_scene_lighting import resolve_lighting
from obj_daylight_post import postprocess, visible_body_alpha, read_alpha, audit_alpha_coverage


class LightingV2Tests(unittest.TestCase):
    def test_defaults_and_overrides_are_explicit(self):
        with patch.dict(os.environ, {}, clear=True):
            day = resolve_lighting({'mode': 'day', 'sun_energy': 1.2, 'contact_energy': 300})
            self.assertEqual(day['sun_energy'], 2.8)
            self.assertEqual(day['contact_energy'], 40)
            self.assertEqual(resolve_lighting(day, {'sun_energy': 1.7})['sun_energy'], 1.7)
            self.assertEqual(resolve_lighting(day, {'version': 'v1'})['sun_energy'], 1.2)
            self.assertEqual(resolve_lighting({'mode': 'night'})['sun_energy'], 0)
            self.assertEqual(resolve_lighting({'mode': 'night'})['contact_energy'], 160)
            with self.assertRaises(ValueError):
                resolve_lighting({}, {'sun_energy': float('nan')})
        with patch.dict(os.environ, {'OBJ_LIGHTING_V1': '1'}):
            self.assertEqual(resolve_lighting({})['version'], 'v1')

    def test_hdri_priority_and_missing_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'test.hdr'
            path.write_bytes(b'fixture')
            with patch.dict(os.environ, {}, clear=True):
                d = resolve_lighting({}, {'hdri_path': str(path)}, True)
                self.assertEqual(d['environment'], 'hdri')
                self.assertEqual(resolve_lighting({}, {'hdri_path': str(path)+'missing'}, True)['environment'], 'nishita')
                self.assertEqual(resolve_lighting({'mode': 'night'}, {'hdri_path': str(path)}, True)['environment'], 'constant')

    def test_dark_material_alpha_not_rgb_and_far_objects(self):
        fg = np.zeros((4, 5, 4), np.uint8)
        fg[1:3, 1:4, 3] = 255  # completely black, fully opaque body
        depth = np.full((4, 5), np.inf, np.float32)
        depth[1:3, 1:4] = 150.  # previous 60m cutoff must not truncate it
        alpha = visible_body_alpha(fg, depth)
        self.assertEqual(int(np.count_nonzero(alpha)), 6)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder)/'rgba.png')
            cv2.imwrite(path, fg)
            np.testing.assert_array_equal(read_alpha(path), fg[:, :, 3])
        foreground = np.zeros((4, 5), bool); foreground[1, 1] = True
        rd = np.full((4, 5), np.nan, np.float32); rd[1, 1] = 100
        self.assertEqual(visible_body_alpha(fg, depth, rd, foreground)[1, 1], 0)

    def test_post_is_opt_in_deterministic_and_preserves_background(self):
        rng = np.random.RandomState(3)
        image = rng.randint(0, 255, (30, 40, 3)).astype(np.uint8)
        alpha = np.zeros((30, 40), np.uint8); alpha[10:20, 12:25] = 255
        np.testing.assert_array_equal(postprocess(image, alpha), image)
        result = postprocess(image, alpha, enabled=True)
        np.testing.assert_array_equal(result[alpha == 0], image[alpha == 0])
        np.testing.assert_array_equal(result, postprocess(image, alpha, enabled=True))
        self.assertTrue(np.any(result[alpha > 0] != image[alpha > 0]))

    def test_coverage_counts_stems_not_mask_variants(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root/'annotations').mkdir()
            for stem, status in [('1', 'synthetic'), ('2', 'track_hidden')]:
                alpha = np.full((3, 4), 255 if stem == '1' else 0, np.uint8)
                cv2.imwrite(str(root/(stem+'_alpha.png')), alpha)
                cv2.imwrite(str(root/('_depth_'+stem+'_alpha.png')), alpha)
                (root/'annotations'/(stem+'.json')).write_text(json.dumps(dict(width=4,height=3,frame_status=status)), encoding='utf8')
            report = audit_alpha_coverage(folder, ['1','2'])
            self.assertTrue(report['complete']); self.assertEqual(report['masks'], 2)
            self.assertEqual(report['rendered'], 1); self.assertEqual(report['hidden'], 1)
            self.assertFalse(audit_alpha_coverage(folder, ['1','2','3'])['complete'])


if __name__ == '__main__':
    unittest.main()
