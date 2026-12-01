"""Detect odometry startup locking; accept reverse ICP only with agreement."""
import numpy as np

def speeds(poses,stems):
    t=np.asarray([float(s) for s in stems]);dt=np.abs(np.diff(t))
    if np.any(dt<=0):raise ValueError('重复时间戳')
    xyz=np.asarray([poses[s][:2,3] for s in stems])
    return np.linalg.norm(np.diff(xyz,axis=0),axis=1)/dt

def startup_anomaly(poses,stems):
    if len(stems)<12:return False
    v=speeds(poses,stems);head=v[:min(8,max(3,len(v)//5))];tail=v[-max(8,len(v)//3):]
    dt=np.abs(np.diff(np.asarray([float(s) for s in stems])))
    accel=np.abs(np.diff(v))/((dt[1:]+dt[:-1])/2)
    return bool(np.median(tail)>3 and np.median(head)<.25*np.median(tail) and np.max(accel[:min(15,len(accel))])>30)

def reverse_agreement(forward,reverse,stems):
    n=len(stems);translation=[];rotation=[]
    for i in range(max(1,n//2),n):
        a=np.linalg.inv(forward[stems[i-1]])@forward[stems[i]];b=np.linalg.inv(reverse[stems[i-1]])@reverse[stems[i]]
        translation.append(float(np.linalg.norm(a[:3,3]-b[:3,3])))
        rotation.append(float(np.degrees(np.arccos(np.clip((np.trace(a[:3,:3]@b[:3,:3].T)-1)/2,-1,1)))))
    vf=speeds(forward,stems);vr=speeds(reverse,stems);baseline=float(np.median(vf[-max(8,len(vf)//3):]))
    good=not startup_anomaly(reverse,list(reversed(stems))) and np.median(vr[:8])>max(2,baseline*.4) and np.median(vr[-8:])>max(2,baseline*.4) and np.median(translation)<.25 and np.percentile(translation,90)<.6 and np.median(rotation)<.5 and np.percentile(rotation,90)<1.5
    return bool(good),{'median_delta_translation_m':float(np.median(translation)),'median_delta_rotation_deg':float(np.median(rotation))}
