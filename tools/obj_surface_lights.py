"""Verified lamp surfaces for atlas-textured models with no lamp materials."""
import hashlib
import json
import math
import os

PROFILE_PATH=os.path.join(os.path.dirname(os.path.dirname(__file__)),'config','obj_lamp_surfaces.json')


def profiles():
    with open(PROFILE_PATH,encoding='utf8') as f:
        return json.load(f)['assets']


def verified_profile(uid, path):
    profile=profiles().get(uid)
    if profile is None:return None
    with open(path,'rb') as f:
        digest=hashlib.sha256(f.read()).hexdigest()
    return profile if digest==profile['model_sha256'] else None


def apply_surface_lights(objects, vehicle, cfg, log=print):
    import bpy
    import numpy as np
    from mathutils import Matrix,Vector
    from vehicle_lights import frame_group_factors
    if not cfg.get('enabled'):return {}
    profile=verified_profile(vehicle['uid'],vehicle.get('glb') or '/data/assets_global/OBJ_3D/canonical/'+vehicle['uid']+'.glb')
    if profile is None:return {}
    rotation=vehicle.get('rotation_matrix')
    r=Matrix(rotation).to_4x4() if rotation is not None else Matrix.Rotation(math.radians(vehicle.get('yaw',0.)),4,'Z')
    pose=Matrix.Translation((vehicle['x'],vehicle['y'],vehicle['z']))@r
    inv=pose.inverted();factors=frame_group_factors(0,10,cfg);touched={}
    for obj in objects:
        if obj.type!='MESH':continue
        obj.data=obj.data.copy();mesh=obj.data;transform=inv@obj.matrix_world;normal_transform=transform.to_3x3().inverted().transposed()
        centers=np.array([list(transform@p.center) for p in mesh.polygons]);normals=np.array([list((normal_transform@p.normal).normalized()) for p in mesh.polygons])
        for region in profile['regions']:
            group=region['group'];factor=factors[group]
            selected=np.flatnonzero((np.abs(centers-np.array(region['center']))<=np.array(region['half_size'])).all(axis=1)&(normals@np.array(region['normal'])>=region['normal_dot_min']))
            if not len(selected):continue
            attr_name='verified_lamp_gain_'+group
            gains=mesh.attributes.new(name=attr_name,type='FLOAT',domain='POINT')
            for vertex_index in {int(v) for face_index in selected for v in mesh.polygons[int(face_index)].vertices}:
                point=transform@mesh.vertices[vertex_index].co
                radius2=((point.y-region['center'][1])/region['half_size'][1])**2+((point.z-region['center'][2])/region['half_size'][2])**2
                gains.data[vertex_index].value=.30+.70*math.sqrt(max(0.,1.-radius2))
            slots={}
            for face_index in selected:
                poly=mesh.polygons[int(face_index)];original=poly.material_index
                if original not in slots:
                    mat=mesh.materials[original].copy();mat.name+='__verified_'+group
                    bsdf=next((n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
                    if bsdf is None:continue
                    for name in ('Emission Color','Emission Strength'):
                        for link in list(bsdf.inputs[name].links):mat.node_tree.links.remove(link)
                    bsdf.inputs['Emission Color'].default_value=(*region['color'],1.)
                    attribute=mat.node_tree.nodes.new('ShaderNodeAttribute');attribute.attribute_name=attr_name
                    multiply=mat.node_tree.nodes.new('ShaderNodeMath');multiply.operation='MULTIPLY';multiply.inputs[1].default_value=region['strength']*factor
                    mat.node_tree.links.new(attribute.outputs['Fac'],multiply.inputs[0]);mat.node_tree.links.new(multiply.outputs[0],bsdf.inputs['Emission Strength'])
                    mesh.materials.append(mat);slots[original]=len(mesh.materials)-1
                poly.material_index=slots[original]
            touched[group]=touched.get(group,0)+len(selected)
    if touched.get('head') and factors['head']>0:
        head=next(r for r in profile['regions'] if r['group']=='head');spot=profile['head_spot']
        data=bpy.data.lights.new('MotorcycleLowBeam','SPOT');data.energy=spot['power_w']*factors['head'];data.color=head['color'];data.spot_size=math.radians(spot['angle_deg']);data.spot_blend=spot['blend'];data.shadow_soft_size=.055
        lamp=bpy.data.objects.new('MotorcycleLowBeam',data);bpy.context.scene.collection.objects.link(lamp)
        lamp.location=pose@Vector((head['center'][0]+.025,head['center'][1],head['center'][2]))
        direction=r.to_3x3()@Vector((1.,0.,-math.tan(math.radians(spot['down_deg']))));lamp.rotation_euler=direction.to_track_quat('-Z','Y').to_euler()
    log('lights surface '+vehicle['uid']+' '+str(touched))
    return touched


def add_lamp_glow(composite, foreground, permitted, surface_valid, vehicles, K, R, t):
    """Small sensor halo, sourced only from visible, projected lamp surfaces."""
    import cv2
    import numpy as np
    from obj_ground_pose import ground_rotation, box_corners
    out=np.asarray(composite,dtype=np.float32).copy();h,w=out.shape[:2]
    index=profiles();camera=-np.asarray(R).T@np.asarray(t).reshape(3)
    for vehicle in vehicles:
        profile=index.get(vehicle['uid'])
        if not profile:continue
        rotation=np.asarray(vehicle.get('rotation_matrix',ground_rotation(math.radians(vehicle.get('yaw',0)),[0,0,1.])))
        base=np.array([vehicle['x'],vehicle['y'],vehicle['z']])
        for region in profile['regions']:
            center=base+rotation@np.array(region['center']);normal=rotation@np.array(region['normal'])
            if normal@(camera-center)<=0:continue
            half=np.array(region['half_size']);corners=box_corners(np.array(region['center'])-[0,0,half[2]],half*2,np.eye(3))@rotation.T+base
            cp=corners@np.asarray(R).T+np.asarray(t).reshape(3)
            if (cp[:,2]<=.1).any():continue
            uv=cp@np.asarray(K).T;uv=uv[:,:2]/uv[:,2:3]
            x0,y0=np.floor(uv.min(axis=0)-2).astype(int);x1,y1=np.ceil(uv.max(axis=0)+2).astype(int)
            x0=max(0,x0);y0=max(0,y0);x1=min(w,x1+1);y1=min(h,y1+1)
            if x0>=x1 or y0>=y1:continue
            rgb=foreground[y0:y1,x0:x1,:3].astype(np.float32)
            active=permitted[y0:y1,x0:x1]&surface_valid[y0:y1,x0:x1]&(foreground[y0:y1,x0:x1,3]>20)
            if region['group']=='tail':active&=(rgb[:,:,2]>100)&(rgb[:,:,2]>rgb[:,:,1]*1.8)&(rgb[:,:,2]>rgb[:,:,0]*1.8)
            else:active&=(rgb.min(axis=2)>145)
            signal=np.zeros((h,w,3),np.float32)
            signal[y0:y1,x0:x1]=rgb*active[:,:,None]
            sigma=profile.get('halo',{}).get('sigma_px_1080',.9)*h/1080
            # Optical spread may extend a pixel beyond the emitter, but a fully
            # occluded emitter cannot generate any halo.
            out+=cv2.GaussianBlur(signal,(0,0),max(.5,sigma))*profile.get('halo',{}).get('strength',.18)
    return np.clip(out,0,255).astype(np.uint8)
