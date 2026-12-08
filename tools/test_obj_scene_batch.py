import copy,json,sys,tempfile,unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dashboard'))
import obj_scene_batch as batch
import clip_task_api as api

class BatchTests(unittest.TestCase):
    def template(self):return {'placements':[{'uid':'moto','x':20,'y':0,'yaw':0,'speed':0,'speed_mode':'relative','route':[[20,0],[40,0]]},{'uid':'truck','x':35,'y':3,'yaw':0,'speed':1,'speed_mode':'relative'}],'country':'CN','opacity_strength':1.5}
    def test_template_is_deep_copied_and_validated(self):
        p=self.template()['placements'];out=api.normalize_placements(p,{'moto':{},'truck':{}});out[0]['route'][1][0]=100
        self.assertEqual(p[0]['route'][1][0],40)
        with self.assertRaises(ValueError):api.normalize_placements(p,{'truck':{}})
    def test_saved_cone_following_ego_is_reset_to_fixed_world_placement(self):
        old = dict(self.template()['placements'][0], uid='cone')
        fixed, = api.normalize_placements([old], {'cone': {'class': 'cone'}})
        self.assertEqual((fixed['speed'], fixed['speed_mode'], fixed['route_reference']),
                         (0., 'absolute', 'world'))
        self.assertNotIn('route', fixed)
        self.assertEqual(old['speed_mode'], 'relative')
    def test_discovery_and_pipeline_for_every_clip_with_isolated_failures(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'sources';root.mkdir();renders=Path(td)/'renders';renders.mkdir();batches=Path(td)/'batches';job='objbatch_'+'a'*32;folder=batches/job;folder.mkdir(parents=True)
            for n in ['a','b','c']:(root/n/'cam_st_x2f_front').mkdir(parents=True);(root/n/'marker').write_text(n)
            data={'job':job,'phase':'starting','source':str(root),'snapshot':self.template(),'template_hash':'xyz','created':1,'clips':[]};batch._write(folder,data);calls=[]
            def start(body,defer=False):
                self.assertTrue(defer);calls.append(copy.deepcopy(body));name=Path(body['path']).name
                if name=='c':raise ValueError('clip c missing calibration')
                child='objtask_20261128_010000_'+('a'*6 if name=='a' else 'b'*6);out=renders/child;out.mkdir();(out/'task.json').write_text(json.dumps({'created':1,'deferred':True}));return {'job':child,'out':str(out),'frames':50}
            def state(child):return {'state':'done' if child.endswith('aaaaaa') else 'failed','done':50 if child.endswith('aaaaaa') else 0,'error':None if child.endswith('aaaaaa') else 'real cloud collision'}
            with mock.patch.object(batch,'ROOT',batches),mock.patch.object(api,'OUT',str(renders)),mock.patch.object(api,'start',side_effect=start),mock.patch.object(api,'launch_deferred') as launch,mock.patch.object(api,'status',side_effect=state),mock.patch.object(api,'versions',return_value={'obj':'test'}):
                batch.run(job);result=batch.status(job)
            self.assertEqual([Path(c['path']).name for c in calls],['a','b','c']);self.assertEqual(launch.call_count,2)
            self.assertEqual([c['state'] for c in result['clips']],['done','failed','failed'])
            self.assertEqual(calls[0]['placements'],calls[1]['placements']);self.assertNotEqual(calls[0]['path'],calls[1]['path'])
            for n in ['a','b','c']:self.assertEqual((root/n/'marker').read_text(),n);self.assertEqual(sorted(p.name for p in (root/n).iterdir()),['cam_st_x2f_front','marker'])
            self.assertEqual(len(list(renders.glob('*/task.json'))),3)
    def test_request_id_reuses_batch_not_jobs(self):
        with tempfile.TemporaryDirectory() as td:
            body=dict(self.template(),root='input',request_id='b'*32)
            with mock.patch.object(batch,'ROOT',Path(td)),mock.patch.object(api,'resolve',return_value='/readonly/root'),mock.patch.object(api,'assets',return_value=[{'uid':'moto','class':'motorcycle'},{'uid':'truck','class':'truck'}]),mock.patch.object(api,'country_code',return_value='CN'),mock.patch.object(api,'versions',return_value={}),mock.patch.object(batch.subprocess,'Popen',return_value=mock.Mock(pid=123)) as spawn:
                a=batch.create(body);b=batch.create(body);self.assertEqual(a['job'],b['job']);self.assertEqual(spawn.call_count,1)
                body['placements'][0]['x']=21;body['placements'][0]['route'][0][0]=21
                with self.assertRaises(ValueError):batch.create(body)
    def test_parent_path_uses_a_valid_reference_without_limiting_batch_clips(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for name in ['a','b']:(root/name/'cam_st_x2f_front').mkdir(parents=True)
            (root/'b'/'lidar_hs_pandar128_topmiddle').mkdir();(root/'b'/'lidar_hs_pandar128_topmiddle'/'123.bin').write_bytes(b'x')
            def inspect(path):return {'ok':True,'path':path,'first':'123','frames':50,'camera':'cam_st_x2f_front'}
            with mock.patch.object(api,'resolve',return_value=str(root)),mock.patch.object(api,'inspect',side_effect=inspect):
                info=batch.input_info(str(root));self.assertEqual(info['kind'],'batch');self.assertEqual(info['reference_clip'],str((root/'b').resolve()))
                self.assertEqual(batch.discover(str(root)),[str((root/'a').resolve()),str((root/'b').resolve())])
    def test_random_and_manual_options_use_same_setup_as_single_clip(self):
        assets=[{'uid':'a','class':'car'},{'uid':'b','class':'truck'},{'uid':'c','class':'motorcycle'}]
        with mock.patch.object(api,'assets',return_value=assets):
            setup=api.build_obj_setup({'asset_mode':'random','count':2,'trajectory':'follow_road','opacity_strength':.8})
            self.assertEqual(len(setup['specs']),2);self.assertEqual(setup['mode'],'follow_road');self.assertEqual(setup['opacity_strength'],.8)
            setup=api.build_obj_setup({'asset_mode':'manual','asset_id':'b','trajectory':'straight','count':1})
            self.assertEqual(setup['specs'][0]['uid'],'b')
if __name__=='__main__':unittest.main()
