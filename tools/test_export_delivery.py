import unittest,tempfile,json,math,os,sys
from pathlib import Path
import numpy as np
import cv2
import xml.etree.ElementTree as ET
from export_to_label import export_annotation

class ObjExportTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.base=Path(self.tmp.name);self.job=self.base/'objtask_test';self.source=self.base/'source';self.stem='123.100'
  for d in [self.job/'annotations',self.job/'render_configs',self.source/'label_lidar_hs_pandar128_topmiddle']:d.mkdir(parents=True)
  cap=ET.Element('Lidar');ci=ET.SubElement(cap,'CaptureInfo');ego=ET.SubElement(ci,'EgoPoseParam',validFlag='1')
  for k,v in dict(wx=370548.7589438398,wy=3462099.8657419593,wz=16.0128,roll=.01,pitch=-.02,yaw=1.5,qx=0,qy=0,qz=0,qw=1).items():ET.SubElement(ego,k).text=str(v)
  cam=ET.SubElement(ET.SubElement(ci,'Lidar2CamParam'),'cam_test')
  for i,v in enumerate([100,0,50,0,100,50,0,0,1]):ET.SubElement(cam,'intrinsic_matrix%d'%i).text=str(v)
  for prefix,vals in [('distortion_coeffs',[.1]*8),('rotation_vector',[0,0,0]),('translation_vector',[0,0,0])]:
   for i,v in enumerate(vals):ET.SubElement(cam,prefix+str(i)).text=str(v)
  ET.SubElement(ci,'VehicleInfo',validFlag='0');ET.SubElement(ci,'CustomField').text='must preserve'
  li=ET.SubElement(cap,'LabelInfo');g=ET.SubElement(li,'Vehicle',Amount='1');obj=ET.SubElement(g,'Object',ID='7',tracking_id='12',kind='truck');ET.SubElement(obj,'custom_real').text='keep'
  (self.source/'cam_test').mkdir();cv2.imwrite(str(self.source/'cam_test'/f'{self.stem}.jpg'),np.zeros((100,100,3),np.uint8))
  self.xml=self.source/'label_lidar_hs_pandar128_topmiddle'/f'{self.stem}.xml';ET.ElementTree(cap).write(self.xml)
  json.dump({'source_clip':str(self.source),'ego_pose_cache':str(self.job/'poses.json'),'training_eligible':False},open(self.job/'trajectory_manifest.json','w'))
  json.dump({'poses':{self.stem:np.eye(4).tolist()}},open(self.job/'poses.json','w'))
  json.dump({'K':dict(fx=100,fy=100,cx=50,cy=50),'T':np.eye(4).tolist()},open(self.job/'render_configs'/f'{self.stem}.json','w'))
  self.ann={'frame':self.stem,'telemetry':{'camera':'cam_test'},'frame_status':'synthetic','alpha_status':'visible','objects':[{'source':'synthetic','class':'motorcycle','track_id':'one','box3d':{'x':20,'y':2,'z':.3,'dimensions_m':[2.1,.8,1.6],'rotation_matrix':np.eye(3).tolist()},'velocity_mps':[10,1],'velocity_frame':'first_lidar_world_xy'}]}
  self.ap=self.job/'annotations'/f'{self.stem}.json';json.dump(self.ann,open(self.ap,'w'));cv2.imwrite(str(self.job/f'{self.stem}_obj.jpg'),np.zeros((100,100,3),np.uint8))
 def tearDown(self):self.tmp.cleanup()
 def test_preserves_metadata_and_actual_geometry(self):
  fp,n=export_annotation(str(self.ap),str(self.base/'out'),image_space='undistorted');r=ET.parse(fp).getroot();src=ET.parse(self.xml).getroot()
  self.assertEqual(n,1)
  for tag in ['EgoPoseParam','VehicleInfo','CustomField']:
   self.assertEqual([(n.tag,dict(n.attrib),(n.text or '').strip()) for n in r.find('CaptureInfo/'+tag).iter()],[(n.tag,dict(n.attrib),(n.text or '').strip()) for n in src.find('CaptureInfo/'+tag).iter()])
  self.assertEqual(r.findtext('.//custom_real'),'keep')
  o=r.find('.//Rider/Object');self.assertAlmostEqual(float(o.findtext('objWx')),20);self.assertAlmostEqual(float(o.findtext('objWz')),1.1)
  self.assertAlmostEqual(float(o.findtext('objLength')),2.1);self.assertAlmostEqual(float(o.findtext('objVelocityX')),10)
  self.assertEqual(r.findtext('.//distortion_coeffs0'),'0.000000')
 def test_missing_source_fails(self):
  self.xml.unlink()
  with self.assertRaises(ValueError):export_annotation(str(self.ap),str(self.base/'out'))
 def test_missing_geometry_fails(self):
  del self.ann['objects'][0]['box3d'];json.dump(self.ann,open(self.ap,'w'))
  with self.assertRaises(ValueError):export_annotation(str(self.ap),str(self.base/'out'))
 def test_frame_mismatch_fails(self):
  self.ann['frame']='wrong';json.dump(self.ann,open(self.ap,'w'))
  with self.assertRaises(ValueError):export_annotation(str(self.ap),str(self.base/'out'))
 def test_track_id_stable_and_calibration_mismatch_fails(self):
  a,_=export_annotation(str(self.ap),str(self.base/'one'));b,_=export_annotation(str(self.ap),str(self.base/'two'))
  self.assertEqual(ET.parse(a).find('.//Rider/Object').get('tracking_id'),ET.parse(b).find('.//Rider/Object').get('tracking_id'))
  f=self.job/'render_configs'/f'{self.stem}.json';c=json.load(open(f));c['K']['fx']=999;json.dump(c,open(f,'w'))
  with self.assertRaises(ValueError):export_annotation(str(self.ap),str(self.base/'out'))

class DeliveryContractTests(unittest.TestCase):
 def test_tsr_speed_and_direction_do_not_share_default_attributes(self):
  from delivery_export import sign_attributes
  a=sign_attributes({'class':'speed_limit_60'},'TH');self.assertEqual(a['fValue'],'60');self.assertEqual(a['LimitType'],'SPEED')
  b=sign_attributes({'class':'mandatory_keep_left'},'TH');self.assertEqual(b['semanticClass'],'mandatory_keep_left');self.assertEqual(b['firstAttribute'],'INDICATION');self.assertNotIn('LimitType',b);self.assertNotIn('fValue',b)
  with self.assertRaises(ValueError):sign_attributes({'class':'mystery_sign'})
 def test_tsr_frame_preserves_actual_class_and_image(self):
  from delivery_export import export_tsr_frame
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);job=root/'job';(job/'annotations').mkdir(parents=True);out=root/'out';source=root/'123.jpg';cv2.imwrite(str(source),np.zeros((50,60,3),np.uint8));cv2.imwrite(str(job/'sim.jpg'),np.zeros((50,60,3),np.uint8));(job/'task.json').write_text(json.dumps({'country':'TH'}))
   ap=job/'annotations'/'123.json';ap.write_text(json.dumps({'source_path':str(source),'image':'sim.jpg','width':60,'height':50,'objects':[{'class':'speed_limit_60','bbox':[10,10,30,30]}]}))
   r=export_tsr_frame(str(job),str(ap),str(out));node=ET.parse(out/'123.xml').find('.//TrafficSign/Object');self.assertEqual(node.get('fValue'),'60');self.assertEqual(node.get('semanticClass'),'speed_limit_60');self.assertFalse(r['training_eligible'])
 def test_binary_mask_not_accepted_as_gnd_semantics(self):
  from export_tsr_gnd import validate_seg_lane
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'mask.png';cv2.imwrite(str(p),np.full((5,5),255,np.uint8));self.assertFalse(validate_seg_lane(str(p)))
 def test_obj_packet_has_sim_images_xml_and_exact_et(self):
  fixture=ObjExportTests();fixture.setUp()
  try:
   from delivery_export import export_job
   cloud=fixture.source/'lidar_hs_pandar128_topmiddle';cloud.mkdir();(cloud/(fixture.stem+'.bin')).write_bytes(b'original lidar bytes')
   et=fixture.source/'cam_test'/(fixture.stem+'.jpg.et');et.write_bytes(b'realTimestamp:123100,colorTimestamp:123108,exposureTime:14,offsetTimestamp:13,')
   r=export_job('obj',str(fixture.job),str(fixture.base/'delivery'));self.assertTrue(r['ok'],r)
   packet=Path(r['out'])/'source';self.assertEqual((packet/'cam_test_sim'/(fixture.stem+'.jpg.et')).read_bytes(),et.read_bytes())
   self.assertTrue((packet/'cam_test_sim'/(fixture.stem+'.jpg')).exists())
   node=ET.parse(packet/'label_lidar_hs_pandar128_topmiddle_sim'/(fixture.stem+'.xml')).find('.//EgoPoseParam/wx');self.assertEqual(node.text,'370548.7589438398')
   self.assertEqual((packet/'lidar_hs_pandar128_topmiddle'/(fixture.stem+'.bin')).read_bytes(),b'original lidar bytes')
  finally:fixture.tearDown()

if __name__=='__main__':unittest.main()
