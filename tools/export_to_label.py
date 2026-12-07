#!/usr/bin/env python3
"""把仿真产物导出为真实 to_label 格式的 XML（OBJ）。

目标格式（与 18_bev-obj/.../已送/<clip>/<id-ts>/label_lidar_*/<ts>.xml 完全同构）：
  <Lidar>
    <CaptureInfo>
      <EgoPoseParam validFlag="1"> wx,wy,wz,roll,pitch,yaw,qx,qy,qz,qw
      <Lidar2CamParam><cam_st_x2f_front>
          intrinsic_matrix0..8, distortion_coeffs0..7,
          rotation_vector0..2, translation_vector0..2
      </cam_st_x2f_front></Lidar2CamParam>
      <VehicleInfo validFlag="0">...</VehicleInfo>
      <MultiFrameInfo validFlag="1"/>
    </CaptureInfo>
    <LabelInfo>
      <Three Amount="n"/> <Cone Amount="n"/> <Unknown/> <Unsure/> <Special/>
      <Vehicle Amount="n">
        <Object ID="i" tracking_id="t" kind="car">
          uuid, objWx, objWy, objWz, objLength, objWidth, objHeight,
          objYaw, objVelocityX/Y/Z, objRoll, objPitch, objCertainty,
          motion, lidarPtsCnt, inVisible
        </Object>
      </Vehicle>
    </LabelInfo>
  </Lidar>

用法:
    python export_to_label.py --ann <sim_annotation.json> --out <dir>
"""
import argparse
import json
import math
import os
import uuid as _uuid
import xml.dom.minidom as minidom
import xml.etree.ElementTree as ET

# 我们的类别 -> 真实 kind
KIND_MAP = {
    "car": "car", "sedan": "car", "suv": "car", "taxi": "car",
    "police": "car", "van": "van", "truck": "truck", "bus": "bus",
    "tractor": "truck",
}
# GROUP-FULL-8: 真实的 8 个大组
#   Three(三轮车) / Cone(锥桶) / Unknown / Unsure / Special
#   Vehicle(车辆) / Rider(骑行者) / Pedestrian(行人)
GROUP_MAP = {
    "cone": "Cone",
    "traffic_cone": "Cone",
    "three": "Three",
    "tricycle": "Three",
    "rider": "Rider",
    "bicycle": "Rider",
    "motorcycle": "Rider",
    "scooter": "Rider",
    "cyclist": "Rider",
    "pedestrian": "Pedestrian",
    "person": "Pedestrian",
}
# Pedestrian 组专有字段
GROUP_EXTRA = {
    "Pedestrian": ["crowd"],
}


def _fmt(v, nd=6):
    return ("%." + str(nd) + "f") % float(v)


def _uuid_hex(seed):
    """由种子生成稳定的 uuid（同 tracking_id 跨帧一致）。"""
    return _uuid.uuid5(_uuid.NAMESPACE_OID, str(seed)).hex


def _emit_group(parent, gname, objs):
    """GROUP-FULL-8: 输出一个大组（含 Object 列表）。"""
    grp = ET.SubElement(parent, gname, {"Amount": str(len(objs))})
    extras = GROUP_EXTRA.get(gname, [])
    for idx, o in enumerate(objs):
        tid = int(o.get("tracking_id", idx))
        attrs = {"ID": str(idx), "tracking_id": str(tid)}
        kind = o.get("kind") or KIND_MAP.get(
            str(o.get("cls", "")).lower(), "car")
        if gname == "Vehicle":
            attrs["kind"] = kind
        obj = ET.SubElement(grp, "Object", attrs)
        ET.SubElement(obj, "uuid").text = o.get("uuid") or _uuid_hex(tid)
        ET.SubElement(obj, "objWx").text = _fmt(o.get("x", 0.0))
        ET.SubElement(obj, "objWy").text = _fmt(o.get("y", 0.0))
        ET.SubElement(obj, "objWz").text = _fmt(o.get("z", 0.0))
        ET.SubElement(obj, "objLength").text = _fmt(o.get("l", 4.5))
        ET.SubElement(obj, "objWidth").text = _fmt(o.get("w", 1.8))
        ET.SubElement(obj, "objHeight").text = _fmt(o.get("h", 1.5))
        ET.SubElement(obj, "objYaw").text = _fmt(o.get("yaw", 0.0))
        ET.SubElement(obj, "objVelocityX").text = _fmt(o.get("vx", 0.0), 4)
        ET.SubElement(obj, "objVelocityY").text = _fmt(o.get("vy", 0.0), 4)
        ET.SubElement(obj, "objVelocityZ").text = _fmt(o.get("vz", 0.0), 4)
        ET.SubElement(obj, "objRoll").text = _fmt(o.get("roll", 0.0), 6)
        ET.SubElement(obj, "objPitch").text = _fmt(o.get("pitch", 0.0), 6)
        ET.SubElement(obj, "objCertainty").text = _fmt(
            o.get("certainty", 0.9))
        ET.SubElement(obj, "motion").text = str(int(o.get("motion", 1)))
        ET.SubElement(obj, "lidarPtsCnt").text = str(int(o.get("pts", 0)))
        ET.SubElement(obj, "inVisible").text = str(int(o.get("visible", 1)))
        for ex in extras:
            ET.SubElement(obj, ex).text = str(int(o.get(ex, 0)))
    return grp


def build_xml(ego, K, distort, rotvec, tvec, objects, vehicle_info=None,
              timestamp=None):
    """构造 XML 树。

    ego: dict(wx,wy,wz,roll,pitch,yaw,qx,qy,qz,qw)
    K: 长度 9 的 list（行主序 3x3）
    distort: 长度 8 的 list
    rotvec: 长度 3（LiDAR->Cam 旋转向量）
    tvec: 长度 3（LiDAR->Cam 平移）
    objects: [{'kind':..., 'cls':..., 'x','y','z','l','w','h','yaw',
               'vx','vy','vz','certainty','motion','pts','visible',
               'tracking_id'}]
    """
    root = ET.Element("Lidar")

    # ---------- CaptureInfo ----------
    ci = ET.SubElement(root, "CaptureInfo")

    ep = ET.SubElement(ci, "EgoPoseParam", {"validFlag": "1"})
    for k in ("wx", "wy", "wz"):
        ET.SubElement(ep, "w" + k[1] if False else k).text = _fmt(ego[k])
    for k in ("roll", "pitch", "yaw"):
        ET.SubElement(ep, k).text = _fmt(ego[k])
    for k in ("qx", "qy", "qz", "qw"):
        ET.SubElement(ep, k).text = _fmt(ego.get(k, 0.0))

    l2c = ET.SubElement(ci, "Lidar2CamParam")
    cam = ET.SubElement(l2c, "cam_st_x2f_front")
    for i in range(9):
        ET.SubElement(cam, "intrinsic_matrix%d" % i).text = _fmt(K[i])
    for i in range(8):
        ET.SubElement(cam, "distortion_coeffs%d" % i).text = _fmt(
            distort[i] if i < len(distort) else 0.0)
    for i in range(3):
        ET.SubElement(cam, "rotation_vector%d" % i).text = _fmt(rotvec[i])
    for i in range(3):
        ET.SubElement(cam, "translation_vector%d" % i).text = _fmt(tvec[i])

    vi = ET.SubElement(ci, "VehicleInfo",
                       {"validFlag": "1" if vehicle_info else "0"})
    vin = vehicle_info or {}
    for k, dv in (("Timestamp", -999.0), ("Yawrate", -999.0),
                  ("Vehiclespeed", -999.0), ("BrkPdlPos", -999.0),
                  ("WhlAng", -999.0), ("WhlAngGrd", -999.0),
                  ("AccelActuPos", -999.0)):
        ET.SubElement(vi, k).text = _fmt(vin.get(k, dv))
    ET.SubElement(ci, "MultiFrameInfo", {"validFlag": "1"})

    # ---------- LabelInfo ----------
    li = ET.SubElement(root, "LabelInfo")

    groups = {"Three": [], "Cone": [], "Unknown": [], "Unsure": [],
              "Special": [], "Vehicle": [], "Rider": [], "Pedestrian": []}
    for o in objects:
        cls = str(o.get("cls", "")).lower()
        if cls in GROUP_MAP:
            groups[GROUP_MAP[cls]].append(o)
        else:
            groups["Vehicle"].append(o)

    # 空组直接自闭合
    for gname in ("Three", "Cone", "Unknown", "Unsure", "Special"):
        if groups[gname]:
            _emit_group(li, gname, groups[gname])
        else:
            ET.SubElement(li, gname, {"Amount": "0"})

    # Vehicle / Rider / Pedestrian（有对象就展开）
    for gname in ("Vehicle", "Rider", "Pedestrian"):
        _emit_group(li, gname, groups[gname])

    return root


def write_pretty(root, path):
    """按真实数据风格（2 空格缩进）写出。"""
    raw = ET.tostring(root, encoding="utf-8")
    dom = minidom.parseString(raw)
    txt = dom.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")
    # 去掉 minidom 产生的空行
    lines = [ln for ln in txt.split("\n") if ln.strip()]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def xml_to_objects(ann, cam_h=1.5):
    """把我们的仿真标注转成 XML Object 列表。

    我们的 annotation 里 objects 形如：
      {'class': 'car', 'bbox': [...], 'world': {'x':..,'y':..},
       'size': {'L':..,'W':..,'H':..}, 'yaw': .., ...}
    """
    out = []
    for i, o in enumerate(ann.get("objects") or []):
        cls = str(o.get("class") or o.get("cls") or "car").lower()
        world = o.get("world") or {}
        size = o.get("size") or {}
        L = float(size.get("L") or size.get("length") or 4.5)
        W = float(size.get("W") or size.get("width") or 1.8)
        H = float(size.get("H") or size.get("height") or 1.5)
        x = float(world.get("x", o.get("x", 0.0)))
        y = float(world.get("y", o.get("y", 0.0)))
        yaw = float(o.get("yaw", 0.0))
        # objWz = 车辆中心离地高度
        z = H / 2.0
        out.append({
            "cls": cls,
            "kind": KIND_MAP.get(cls, "car"),
            "x": x, "y": y, "z": z,
            "l": L, "w": W, "h": H,
            "yaw": yaw,
            "vx": float(o.get("vx", 0.0)),
            "vy": float(o.get("vy", 0.0)),
            "vz": 0.0,
            "certainty": float(o.get("score", o.get("certainty", 0.9))),
            "motion": 1 if o.get("synthetic") else 0,
            "pts": int(o.get("lidar_pts", 0)),
            "visible": 1,
            "tracking_id": int(o.get("tracking_id", i)),
            "uuid": o.get("uuid"),
        })
    return out


def build_objects_from_items(ann, cam_h=1.5):
    """BUILD-OBJ-FROM-ITEMS: 兼容多种输入结构的对象转换。

    支持:
      {'objects': [{'class','world':{x,y},'size':{L,W,H},'yaw',...}]}
      [{'cls':'car','x':..,'y':..,'L':..,...}]
    """
    if isinstance(ann, dict):
        items = ann.get("objects") or []
    elif isinstance(ann, list):
        items = ann
    else:
        items = []

    out = []
    for i, o in enumerate(items):
        cls = str(o.get("class") or o.get("cls") or "car").lower()
        world = o.get("world") or {}
        size = o.get("size") or {}
        L = float(size.get("L") or o.get("L") or
                  o.get("length") or 4.5)
        W = float(size.get("W") or o.get("W") or o.get("width") or 1.8)
        H = float(size.get("H") or o.get("H") or o.get("height") or 1.5)
        x = float(world.get("x", o.get("x", 0.0)))
        y = float(world.get("y", o.get("y", 0.0)))
        z = float(o.get("z", H / 2.0))
        yaw = float(o.get("yaw", 0.0))
        out.append({
            "cls": cls,
            "kind": KIND_MAP.get(cls, "car"),
            "x": x, "y": y, "z": z,
            "l": L, "w": W, "h": H,
            "yaw": yaw,
            "vx": float(o.get("vx", 0.0)),
            "vy": float(o.get("vy", 0.0)),
            "vz": 0.0,
            "certainty": float(o.get("score", o.get("certainty", 0.9))),
            "motion": 1 if o.get("synthetic") else 0,
            "pts": int(o.get("lidar_pts", 0)),
            "visible": 1,
            "tracking_id": int(o.get("tracking_id", i)),
            "uuid": o.get("uuid"),
        })
    return out


def export_annotation(ann_path, out_dir, source_xml=None, image_space="original"):
    """Export same-frame source metadata and actual rendered 3D annotations.

    Rendered OBJ images are undistorted; only the selected camera distortion
    coefficients change to zero. Original CaptureInfo is kept in a sidecar.
    Missing geometry/calibration is an error, never a zero/default fallback.
    """
    import copy, hashlib, shutil
    import numpy as np
    ann_path = os.path.abspath(ann_path)
    job_dir = os.path.dirname(os.path.dirname(ann_path))
    stem = os.path.splitext(os.path.basename(ann_path))[0]
    ann = json.load(open(ann_path, encoding='utf-8'))
    if str(ann.get('frame')) != stem:
        raise ValueError('annotation frame does not match filename')
    manifest_path = os.path.join(job_dir, 'trajectory_manifest.json')
    manifest = json.load(open(manifest_path, encoding='utf-8'))
    source = manifest.get('source_clip')
    camera = (ann.get('telemetry') or {}).get('camera')
    if not source or not camera:
        raise ValueError('missing source clip or same-frame camera provenance')
    if source_xml is None:
        candidates = [os.path.join(source, 'label_lidar_hs_pandar128_topmiddle', stem+'.xml'),
                      os.path.join(source, 'label_lidar_hs_pandar128_topmiddle_align', camera, stem+'.xml'),
                      os.path.join(source, 'label_lidar_hs_pandar128_topmiddle', camera, stem+'.xml')]
        source_xml = next((x for x in candidates if os.path.isfile(x)), None)
    if not source_xml or os.path.splitext(os.path.basename(source_xml))[0] != stem:
        raise ValueError('missing same-frame original XML: '+stem)
    original = ET.parse(source_xml).getroot()
    root = copy.deepcopy(original)
    capture = root.find('CaptureInfo')
    selected = root.find('./CaptureInfo/Lidar2CamParam/'+camera)
    ego = root.find('./CaptureInfo/EgoPoseParam')
    if capture is None or selected is None or ego is None:
        raise ValueError('source XML missing CaptureInfo, EgoPoseParam or selected camera')
    for tag in ('wx','wy','wz','roll','pitch','yaw','qx','qy','qz','qw'):
        value = float(ego.findtext(tag))
        if not math.isfinite(value): raise ValueError('invalid source ego '+tag)
    cfg_path = os.path.join(job_dir, 'render_configs', stem+'.json')
    if not os.path.isfile(cfg_path):
        raise ValueError('missing same-frame rendering calibration')
    cfg = json.load(open(cfg_path, encoding='utf-8'))
    source_k = np.array([float(selected.findtext('intrinsic_matrix%d'%i)) for i in range(9)]).reshape(3,3)
    k = cfg['K']; render_k = np.array([[k['fx'],0,k['cx']],[0,k['fy'],k['cy']],[0,0,1.]])
    if not np.allclose(source_k,render_k,rtol=0,atol=1e-5):
        raise ValueError('source/render intrinsic mismatch; refusing guessed calibration')
    import cv2
    rv = np.array([float(selected.findtext('rotation_vector%d'%i)) for i in range(3)])
    tv = np.array([float(selected.findtext('translation_vector%d'%i)) for i in range(3)])
    expected = np.eye(4); expected[:3,:3]=cv2.Rodrigues(rv)[0];expected[:3,3]=tv
    if not np.allclose(expected,np.asarray(cfg['T']),rtol=0,atol=2e-5):
        raise ValueError('source/render extrinsic mismatch')
    # The image is pinhole/undistorted. Preserve original K, extrinsics, ego,
    # VehicleInfo, other cameras, real labels and all unknown source fields.
    distortion=np.array([float(selected.findtext('distortion_coeffs%d'%i,'0')) for i in range(8)])
    if image_space not in ('original','undistorted'):raise ValueError('invalid export image space')
    if image_space=='undistorted':
        for i in range(8):
            node=selected.find('distortion_coeffs%d'%i)
            if node is None:node=ET.SubElement(selected,'distortion_coeffs%d'%i)
            node.text='0.000000'
    li=root.find('LabelInfo')
    if li is None:li=ET.SubElement(root,'LabelInfo')
    existing_ids={int(o.get('tracking_id')) for o in li.findall('.//Object') if str(o.get('tracking_id','')).lstrip('-').isdigit()}
    pose_file=manifest.get('ego_pose_cache'); poses=None
    if pose_file and os.path.isfile(pose_file):
        cached=json.load(open(pose_file,encoding='utf-8')).get('poses')
        poses=cached if isinstance(cached,dict) else {q['stem']:q['pose'] for q in cached}
    groups={};exported=[];job=os.path.basename(job_dir)
    for item in ann.get('objects') or []:
        if item.get('source') != 'synthetic': continue  # Original labels come from original XML.
        box=item.get('box3d') or {}; dims=np.asarray(box.get('dimensions_m'),float)
        base=np.array([box.get('x'),box.get('y'),box.get('render_base_z',box.get('z'))],float)
        rotation=np.asarray(box.get('rotation_matrix'),float)
        if dims.shape!=(3,) or base.shape!=(3,) or rotation.shape!=(3,3) or not np.isfinite(np.r_[dims,base,rotation.ravel()]).all() or (dims<=0).any():
            raise ValueError('missing/invalid synthetic 3D geometry')
        if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5) or np.linalg.det(rotation)<.999:
            raise ValueError('invalid synthetic box rotation')
        tid=item.get('track_id')
        if not tid:raise ValueError('missing synthetic track_id')
        stable=job+'|'+str(tid)
        numeric=1000000000 + int(hashlib.sha256(stable.encode()).hexdigest()[:12],16)%1000000000
        if numeric in existing_ids: raise ValueError('synthetic/source tracking_id collision')
        existing_ids.add(numeric)
        center=base+rotation@np.array([0.,0.,dims[2]/2])
        velocity=np.asarray(item.get('velocity_mps'),float)
        if velocity.shape not in ((2,),(3,)) or not np.isfinite(velocity).all():
            raise ValueError('missing synthetic metric velocity')
        if len(velocity)==2:velocity=np.r_[velocity,0.]
        frame=item.get('velocity_frame')
        if frame=='first_lidar_world_xy':
            if not poses or stem not in poses:raise ValueError('missing velocity coordinate transform')
            first=min(poses,key=float);relative=np.linalg.inv(np.asarray(poses[first]))@np.asarray(poses[stem])
            velocity=relative[:3,:3].T@velocity
        elif frame not in ('lidar','current_lidar'):
            raise ValueError('unknown synthetic velocity coordinate frame')
        cls=str(item.get('class') or '').lower()
        if not cls:raise ValueError('missing object class')
        obj={'cls':cls,'kind':KIND_MAP.get(cls,cls),'x':center[0],'y':center[1],'z':center[2],
             'l':dims[0],'w':dims[1],'h':dims[2],
             'yaw':math.atan2(rotation[1,0],rotation[0,0]),
             'pitch':math.asin(float(np.clip(-rotation[2,0],-1,1))),
             'roll':math.atan2(rotation[2,1],rotation[2,2]),
             'vx':velocity[0],'vy':velocity[1],'vz':velocity[2],
             'certainty':1.,'motion':int(np.linalg.norm(velocity)>.1),'pts':0,
             'visible':int(ann.get('alpha_status')!='empty_occluded'),
             'tracking_id':numeric,'uuid':_uuid_hex(stable)}
        groups.setdefault(GROUP_MAP.get(cls,'Vehicle'),[]).append(obj)
        exported.append({'track_id':tid,'xml_tracking_id':numeric,'class':cls,'center_lidar_m':center.tolist()})
    if not exported and ann.get('frame_status')=='synthetic':
        raise ValueError('synthetic frame has no exportable objects')
    for gname,objects in groups.items():
        group=li.find(gname)
        if group is None:group=ET.SubElement(li,gname)
        temporary=ET.Element('Temporary');_emit_group(temporary,gname,objects)
        used={o.get('ID') for o in group.findall('Object')};next_id=0
        for obj in temporary.find(gname):
            while str(next_id) in used:next_id+=1
            obj.set('ID',str(next_id));used.add(str(next_id));group.append(obj)
        group.set('Amount',str(len(group.findall('Object'))))
    image=os.path.join(job_dir,stem+'_obj.jpg')
    if not os.path.isfile(image):raise ValueError('missing corresponding rendered image')
    out_dir=os.path.abspath(out_dir);os.makedirs(out_dir,exist_ok=True)
    xml_path=os.path.join(out_dir,stem+'.xml')
    tmp=xml_path+'.tmp';write_pretty(root,tmp);os.replace(tmp,xml_path)
    output_image=os.path.join(out_dir,stem+'.jpg')
    if image_space=='original':
        original_image=os.path.join(source,camera,stem+'.jpg')
        raw=cv2.imread(original_image);sim=cv2.imread(image)
        if raw is None or sim is None or raw.shape!=sim.shape:raise ValueError('missing/mismatched original image')
        h,w=raw.shape[:2]
        if distortion.any():
            yy,xx=np.indices((h,w),dtype=np.float32)
            coords=np.stack((xx,yy),axis=-1).reshape(-1,1,2)
            und=cv2.undistortPoints(coords,source_k,distortion,P=source_k).reshape(h,w,2)
            rec=cv2.remap(sim,und[:,:,0],und[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            valid=(und[:,:,0]>=0)&(und[:,:,0]<=w-1)&(und[:,:,1]>=0)&(und[:,:,1]<=h-1)&np.isfinite(und).all(axis=2)
            rec[~valid]=raw[~valid]
        else:rec=sim
        if not cv2.imwrite(output_image,rec,[cv2.IMWRITE_JPEG_QUALITY,98]):raise IOError('image export failed')
    else:shutil.copy2(image,output_image)
    open(os.path.join(out_dir,stem+'_ctrl.txt'),'w').close()
    provenance={'schema':1,'job':job,'frame':stem,'source_xml':source_xml,
                'source_xml_sha256':hashlib.sha256(open(source_xml,'rb').read()).hexdigest(),
                'image_space':('original_distorted' if image_space=='original' else 'undistorted_pinhole'),'camera':camera,
                'ego_pose_source':'same_frame_original_xml','ego_pose_modified':False,
                'calibration_note':('Entire original CaptureInfo preserved; simulated image mapped back to original camera distortion' if image_space=='original' else 'Original K/extrinsics preserved; selected camera distortion zeroed for pinhole image'),
                'original_capture_info_xml':ET.tostring(original.find('CaptureInfo'),encoding='unicode'),
                'object_position_frame':'current_lidar','object_position_reference':'3d_box_center',
                'velocity_frame':'current_lidar_absolute','objects':exported,
                'training_eligible':bool(manifest.get('training_eligible',False))}
    with open(os.path.join(out_dir,stem+'_export.json'),'w',encoding='utf-8') as f:json.dump(provenance,f,ensure_ascii=False,indent=2)
    return xml_path,len(exported)


def main():
    ap=argparse.ArgumentParser(description='OBJ same-frame calibrated export; no placeholder metadata')
    ap.add_argument('--ann',required=True)
    ap.add_argument('--out',default='/data/delivery/OBJ')
    ap.add_argument('--source-xml',default=None)
    ap.add_argument('--image-space',choices=['original','undistorted'],default='original')
    args=ap.parse_args()
    path,count=export_annotation(args.ann,args.out,args.source_xml,args.image_space)
    print('写出: %s (%d 个合成对象)'%(path,count))


if __name__=='__main__':main()
