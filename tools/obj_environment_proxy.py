"""Offline low-frequency illumination proxy from one calibrated LDR frame.

Only the observed camera cone contains scene detail. Unobserved directions
use neutral sky/road statistics. This is not recovered HDR illumination.
"""
import cv2
import numpy as np
from obj_linear_composite import srgb_to_linear


def build_environment(background,K,R,foreground_mask,width=1024):
    h,w=background.shape[:2];height=width//2
    hsv=cv2.cvtColor(background,cv2.COLOR_BGR2HSV)
    sky=np.zeros((h,w),bool);sky[:int(h*.4)]=True
    sky&=(hsv[:,:,1]<100)&(hsv[:,:,2]>100)&~foreground_mask
    road=np.zeros((h,w),bool);road[int(h*.58):int(h*.78),int(w*.15):int(w*.85)]=True
    road&=(hsv[:,:,1]<80)&(hsv[:,:,2]>25)&(hsv[:,:,2]<200)&~foreground_mask
    if sky.sum()<500 or road.sum()<500:raise ValueError('insufficient sky or road evidence')
    linear=srgb_to_linear(background[:,:,::-1].astype(np.float32)/255.)
    sky_color=np.median(linear[sky],axis=0);road_color=np.median(linear[road],axis=0)
    phi=(np.arange(width,dtype=np.float32)+.5)/width*2*np.pi-np.pi
    theta=(np.arange(height,dtype=np.float32)+.5)/height*np.pi
    longitude,latitude=np.meshgrid(phi,theta)
    directions=np.stack([np.cos(longitude)*np.sin(latitude),np.sin(longitude)*np.sin(latitude),np.cos(latitude)],axis=2)
    blend=np.clip((directions[:,:,2]+.15)/.3,0,1)[:,:,None]
    prior=sky_color*blend+road_color*.7*(1-blend)
    camera=directions@np.asarray(R).T;projected=camera@np.asarray(K).T
    safe=np.maximum(camera[:,:,2],1e-6)
    u=(projected[:,:,0]/safe).astype(np.float32);v=(projected[:,:,1]/safe).astype(np.float32)
    observed=(camera[:,:,2]>.05)&(u>0)&(u<w-1)&(v>0)&(v<h*.78)
    occupied=cv2.remap(foreground_mask.astype(np.uint8),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=1)>0
    observed&=~occupied
    inset=cv2.distanceTransform(observed.astype(np.uint8),cv2.DIST_L2,3)
    weight=np.clip(inset/8.,0,1)[:,:,None]
    sampled=cv2.remap(linear,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    result=sampled*weight+prior*(1-weight)
    # Keep the previous environment's approximate sky energy; source JPEG
    # exposure does not identify absolute radiance. Record this assumption.
    luminance=result[:height//2]@np.array([.2126,.7152,.0722])
    gain=.66/max(float(np.mean(luminance)),.01)
    result*=gain
    return result.astype(np.float32),{'method':'calibrated_LDR_cone_with_neutral_unobserved_hemisphere',
        'physical_HDR_recovered':False,'observed_fraction':float(observed.mean()),'sky_pixels':int(sky.sum()),
        'road_pixels':int(road.sum()),'energy_scale':gain,'sky_energy_reference':'previous_uniform_world_approximation'}
