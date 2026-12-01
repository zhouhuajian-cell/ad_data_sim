"""Display-linear compositing for ISP-processed backgrounds.

Inverse sRGB is an explicit approximation, not recovery of scene radiance.
CG is view-transformed once by Blender into a 16-bit straight-alpha PNG.
"""
import numpy as np


def shadow_receiver_coverage(vehicles,K,R,t,image_shape):
    import cv2
    from obj_ground_pose import ground_rotation
    h,w=image_shape[:2];coverage=np.zeros((h,w),np.uint8)
    for vehicle in vehicles:
        size=vehicle['size'];length=max(3.,float(size[0])+2.);width=max(2.,float(size[1])+2.)
        local=np.array([[-length/2,-width/2,0],[length/2,-width/2,0],[length/2,width/2,0],[-length/2,width/2,0]])
        rotation=np.asarray(vehicle.get('rotation_matrix',ground_rotation(np.deg2rad(vehicle.get('yaw',0)),[0,0,1.])))
        xyz=local@rotation.T+np.array([vehicle['x'],vehicle['y'],vehicle.get('ground_z',vehicle['z'])])
        camera=xyz@np.asarray(R).T+np.asarray(t).reshape(3)
        if (camera[:,2]<=.05).any():continue
        pixels=camera@np.asarray(K).T;pixels=pixels[:,:2]/pixels[:,2:3]
        cv2.fillConvexPoly(coverage,np.rint(pixels*16).astype(np.int32),255,lineType=cv2.LINE_AA,shift=4)
    return coverage.astype(np.float32)/255.


def srgb_to_linear(value):
    value=np.asarray(value,np.float32)
    return np.where(value<=.04045,value/12.92,((value+.055)/1.055)**2.4)


def linear_to_srgb(value):
    value=np.maximum(np.asarray(value,np.float32),0.)
    return np.where(value<=.0031308,value*12.92,1.055*value**(1/2.4)-.055)


def composite_linear(background,foreground,shadow_ratio,permitted=None):
    if background.dtype!=np.uint8 or foreground.dtype!=np.uint16:
        raise ValueError('expected uint8 background and uint16 straight RGBA foreground')
    if foreground.shape!=(*background.shape[:2],4):raise ValueError('frame size mismatch')
    ratio=np.asarray(shadow_ratio,np.float32)
    if ratio.shape!=background.shape or not np.isfinite(ratio).all() or ratio.min()<0:
        raise ValueError('invalid linear shadow ratio')
    allowed=np.ones(background.shape[:2],bool) if permitted is None else np.asarray(permitted,bool)
    if allowed.shape!=background.shape[:2]:raise ValueError('occlusion shape mismatch')
    alpha=foreground[:,:,3].astype(np.float32)/65535.
    alpha*=allowed
    bg=srgb_to_linear(background.astype(np.float32)/255.)
    fg=srgb_to_linear(foreground[:,:,:3].astype(np.float32)/65535.)
    # Real foreground and unknown occluders also protect against synthetic shadows.
    ratio=np.where(allowed[:,:,None],ratio,1.)
    result=fg*alpha[:,:,None]+bg*ratio*(1.-alpha[:,:,None])
    display=np.clip(linear_to_srgb(result),0,1)
    out=np.rint(display*65535.).astype(np.uint16)
    unchanged=(alpha==0)&np.all(ratio==1,axis=2)
    out[unchanged]=background[unchanged].astype(np.uint16)*257
    return out,{'working_space':'display_linear_srgb','camera_response':'inverse_sRGB_approximation',
                'foreground_view_transform':'Blender_AgX_once_before_display_linear_composite',
                'foreground_alpha':'straight','shadow':'independent_linear_multiplier',
                'new_blur':False,'new_grain':False,'background_unchanged_pixels':int(unchanged.sum()),
                'shadow_min':float(ratio.min()),'shadow_max':float(ratio.max())}
