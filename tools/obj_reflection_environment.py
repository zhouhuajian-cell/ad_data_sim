"""Offline reflection probe: calibrated visible scene + explicitly unobserved sky prior.

RGB is linear. Equirectangular image rows start at the north pole. Blender's
longitude runs opposite to atan2(y, x); verified with five axis renders.
No geometry, alpha, labels or diffuse illumination are changed by this module.
"""
import cv2
import numpy as np
from obj_linear_composite import srgb_to_linear


def blender_environment_directions(width=1024):
    if width < 16 or width % 2:
        raise ValueError('width must be even and at least 16')
    phi=(np.arange(width,dtype=np.float32)+.5)/width*2*np.pi-np.pi
    theta=(np.arange(width//2,dtype=np.float32)+.5)/(width//2)*np.pi
    lon,theta=np.meshgrid(phi,theta)
    return np.stack([np.cos(lon)*np.sin(theta),-np.sin(lon)*np.sin(theta),np.cos(theta)],axis=2)


def build_reflection_environment(background,K,R,t,foreground_mask,sky_prior_rgb,center,
                                 road_z=0.,width=1024,surround_prior_rgb=None):
    h,w=background.shape[:2]
    if foreground_mask.shape!=(h,w):raise ValueError('mask shape mismatch')
    hsv=cv2.cvtColor(background,cv2.COLOR_BGR2HSV)
    sky=np.zeros((h,w),bool);sky[:int(h*.30)]=True
    sky&=(hsv[:,:,1]<95)&(hsv[:,:,2]>110)&~foreground_mask
    road=np.zeros((h,w),bool);road[int(h*.60):int(h*.76),int(w*.2):int(w*.8)]=True
    road&=(hsv[:,:,1]<85)&(hsv[:,:,2]>35)&(hsv[:,:,2]<210)&~foreground_mask
    if sky.sum()<500 or road.sum()<500:raise ValueError('insufficient lighting evidence')
    linear=srgb_to_linear(background[:,:,::-1].astype(np.float32)/255.)
    sky_rgb=np.median(linear[sky],axis=0);road_rgb=np.median(linear[road],axis=0)
    directions=blender_environment_directions(width);height=width//2
    prior=cv2.resize(sky_prior_rgb.astype(np.float32),(width,height))
    upper=prior[:height//2];median=np.maximum(np.median(upper,axis=(0,1)),1e-4)
    # Bound unobserved cloud contrast to avoid importing a sun absent from the frame.
    cloud=np.clip(prior/median,.55,1.65)
    sky_field=sky_rgb*(.65+.35*cloud)
    blend=np.clip((directions[:,:,2]+.08)/.18,0,1)[:,:,None]
    result=sky_field*blend+road_rgb*.7*(1-blend)
    if surround_prior_rgb is not None:
        surround=cv2.resize(surround_prior_rgb.astype(np.float32),(width,height))
        # Preserve directional structures in the unobserved horizon, with a
        # bounded HDRI prior. This is not claimed as recovered real geometry.
        band=(np.abs(directions[:,:,2])<.4)
        color=np.maximum(np.median(surround[band],axis=0),1e-4)
        target=(sky_rgb*.5+road_rgb*.5)*.55
        fitted=surround*np.clip(target/color,.02,20.)
        fitted=np.minimum(fitted,sky_rgb*2.)
        horizon=np.exp(-np.square(directions[:,:,2]/.30))[:,:,None]
        result=result*(1-horizon)+fitted*horizon
    K=np.asarray(K);R=np.asarray(R);t=np.asarray(t);center=np.asarray(center)
    mask_guard=cv2.dilate(foreground_mask.astype(np.uint8),np.ones((5,5),np.uint8))
    # Static scene observed in the original calibrated camera cone. Unknown
    # vehicle pixels stay on the prior; they are never copied into reflections.
    q=directions@R.T;z=np.maximum(q[:,:,2],1e-6);p=q@K.T
    u=(p[:,:,0]/z).astype(np.float32);v=(p[:,:,1]/z).astype(np.float32)
    observed=(q[:,:,2]>.05)&(u>1)&(u<w-2)&(v>1)&(v<h*.78)
    occupied=cv2.remap(mask_guard,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=1)>0
    observed&=~occupied
    weight=np.clip(cv2.distanceTransform(observed.astype(np.uint8),cv2.DIST_L2,3)/5.,0,1)[:,:,None]
    sampled=cv2.remap(linear,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    result=sampled*weight+result*(1-weight)
    # Road reflection uses a local ground intersection, not an infinitely
    # distant photograph. This corrects the near-road parallax at the target.
    dz=directions[:,:,2];down=dz<-.03
    lam=(float(road_z)-center[2])/np.minimum(dz,-1e-5)
    xyz=center+directions*lam[:,:,None];cam=xyz@R.T+t
    pixel=cam@K.T;den=np.maximum(cam[:,:,2],1e-5)
    ru=(pixel[:,:,0]/den).astype(np.float32);rv=(pixel[:,:,1]/den).astype(np.float32)
    road_valid=down&(lam>0)&(lam<70)&(cam[:,:,2]>.1)&(ru>1)&(ru<w-2)&(rv>h*.45)&(rv<h*.8)
    blocked=cv2.remap(mask_guard,ru,rv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=1)>0
    road_valid&=~blocked
    patch=cv2.remap(linear,ru,rv,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    rw=np.clip(cv2.distanceTransform(road_valid.astype(np.uint8),cv2.DIST_L2,3)/4.,0,1)[:,:,None]
    result=patch*rw+result*(1-rw)
    gain=.66/max(float(np.mean(sky_rgb)),.01);result*=gain
    if not np.isfinite(result).all():raise ValueError('non-finite reflection map')
    return result.astype(np.float32),{'method':'calibrated_visible_cone_local_road_and_CC0_unobserved_sky_prior','physical_HDR_recovered':False,'longitude_verified_by_axis_render':True,'observed_fraction':float(observed.mean()),'road_projection_fraction':float(road_valid.mean()),'energy_gain':gain,'center':center.tolist(),'diffuse_illumination_changed':False,'unobserved_horizon_HDRI_prior':surround_prior_rgb is not None}
