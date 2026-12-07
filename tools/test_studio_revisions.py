import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import studio_safe as studio


class RevisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.patches=[]
        for key,relative in [('ROOT',''),('STAGE','stage'),('CANON','canonical'),('INDEX','index.json'),('LOCK','lock')]:
            p=patch.object(studio,key,str(self.root/relative));p.start();self.patches.append(p)
        Path(studio.CANON).mkdir();Path(studio.STAGE).mkdir()
        self.old=Path(studio.CANON)/'ext_test.glb';self.old.write_bytes(b'original-model')
        self.source=self.root/'original.glb';self.source.write_bytes(b'original-source')
        self.entry={'uid':'ext_test','path':str(self.old),'src':str(self.source),'true_class':'truck','lwh':[8.5,27,11]}
        Path(studio.INDEX).write_text(json.dumps({'assets':[self.entry]}))

    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.tmp.cleanup()

    def preview_fixture(self):
        task=studio.edit_asset({'uid':'ext_test'})['task'];version='a'*32
        dest=Path(studio.STAGE)/task/version;dest.mkdir()
        model=dest/'model.glb';model.write_bytes(b'corrected-model');(dest/'thumb.png').write_bytes(b'thumbnail')
        meta={'uid':'ext_test','true_class':'truck','yaw_fix_deg':90,'lwh':[8.5,2.66,3.47],
              'model_sha256':studio._sha(str(model)),'replaces_sha256':studio._sha(str(self.old))}
        (dest/'meta.json').write_text(json.dumps(meta))
        return {'task':task,'version':version},dest,meta

    def test_update_preserves_uid_old_model_and_original_source(self):
        body,dest,meta=self.preview_fixture();result=studio.publish(body)
        entries=json.loads(Path(studio.INDEX).read_text())['assets']
        self.assertEqual(len(entries),1);self.assertEqual(entries[0]['uid'],'ext_test')
        self.assertNotEqual(entries[0]['path'],str(self.old))
        self.assertEqual(Path(entries[0]['path']).read_bytes(),b'corrected-model')
        self.assertEqual(self.old.read_bytes(),b'original-model')
        self.assertEqual(self.source.read_bytes(),b'original-source')
        self.assertEqual(entries[0]['lwh'],[8.5,2.66,3.47])

    def test_concurrent_edit_is_rejected_without_overwriting(self):
        body,_,_=self.preview_fixture();self.old.write_bytes(b'updated-elsewhere')
        with self.assertRaises(ValueError):studio.publish(body)
        self.assertEqual(self.old.read_bytes(),b'updated-elsewhere')

    def test_transverse_geometry_cannot_be_published(self):
        body,dest,meta=self.preview_fixture();meta['lwh']=[8.5,27,11]
        (dest/'meta.json').write_text(json.dumps(meta))
        with self.assertRaises(ValueError):studio.publish(body)
        self.assertEqual(json.loads(Path(studio.INDEX).read_text())['assets'][0]['path'],str(self.old))


if __name__=='__main__':unittest.main()
