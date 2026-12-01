"""Offline LiDAR-depth/static-image constraints; metric translations unchanged."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


def refine_sequence(images, poses, stems, cameras, clouds):
    audit=[]
    refined={stems[0]:np.array(poses[stems[0]],float).copy()};reports=[];prev=None
    for i,(image,s) in enumerate(zip(images,stems)):
        cam=cameras[i];K=np.asarray(cam['K'],float);R=np.asarray(cam['R'],float);t=np.asarray(cam['t'],float).reshape(3);dist=np.asarray(cam.get('distortion') or [],float)
        im=cv2.imread(image)
        if im is None:raise ValueError('image missing')
        if dist.size:im=cv2.undistort(im,K,dist,None,K)
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        if i==0:prev=gray;continue
        previous=stems[i-1];raw=np.asarray(poses[s],float);refined[s]=raw.copy();h,w=gray.shape;mask=np.zeros_like(gray);mask[int(h*.2):int(h*.8),int(w*.05):int(w*.95)]=255
        ps=cv2.goodFeaturesToTrack(prev,1200,.015,7,mask=mask);report={'frame':i,'accepted':False}
        if ps is None or len(ps)<30:reports.append(report);prev=gray;continue
        qs,status,_=cv2.calcOpticalFlowPyrLK(prev,gray,ps,None,winSize=(21,21),maxLevel=3);back,bs,_=cv2.calcOpticalFlowPyrLK(gray,prev,qs,None)
        ok=(status.ravel()>0)&(bs.ravel()>0)&(np.linalg.norm(back-ps,axis=2).ravel()<.8);p,q=ps[ok].reshape(-1,2),qs[ok].reshape(-1,2)
        pc=cameras[i-1];kp=np.asarray(pc['K'],float);rp=np.asarray(pc['R'],float);tp=np.asarray(pc['t'],float).reshape(3);xyz=clouds[previous];cp=xyz@rp.T+tp;good=(cp[:,2]>.5)&(xyz[:,0]<150)&np.isfinite(cp).all(axis=1);xyz,cp=xyz[good],cp[good];uv=cp@kp.T;uv=uv[:,:2]/uv[:,2:3];good=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);uv,xyz=uv[good],xyz[good]
        if len(uv)<10:reports.append(report);prev=gray;continue
        distances,indices=cKDTree(uv).query(p,k=1);good=distances<2.;local,q=xyz[indices[good]],q[good]
        if len(q)<24:reports.append(report);prev=gray;continue
        world=(refined[previous]@np.c_[local,np.ones(len(local))].T).T[:,:3]
        def projection(delta):
            rw=raw[:3,:3]@Rotation.from_rotvec(delta).as_matrix();body=(world-raw[:3,3])@rw;camera=body@R.T+t;uv=camera@K.T;return uv[:,:2]/uv[:,2:3]
        initial=np.linalg.norm(projection(np.zeros(3))-q,axis=1);good=initial<8.;world,q=world[good],q[good]
        if len(q)<24:reports.append(report);prev=gray;continue
        train=np.arange(len(q))%3!=0;test=~train;limit=np.deg2rad([.8,.8,.5]);prior=np.deg2rad([.5,.5,.3])
        def residual(delta):return np.r_[(projection(delta)[train]-q[train]).ravel(),delta/prior]
        sol=least_squares(residual,np.zeros(3),bounds=(-limit,limit),loss='soft_l1',f_scale=1.,max_nfev=30);before=np.linalg.norm(projection(np.zeros(3))[test]-q[test],axis=1);after=np.linalg.norm(projection(sol.x)[test]-q[test],axis=1)
        report.update(points=len(q),before=float(np.median(before)),after=float(np.median(after)),p90_after=float(np.percentile(after,90)),correction_deg=np.rad2deg(sol.x).tolist())
        if np.median(after)<np.median(before) and np.percentile(after,90)<4. and np.max(abs(sol.x)/limit)<.95:
            refined[s][:3,:3]=raw[:3,:3]@Rotation.from_rotvec(sol.x).as_matrix();report['accepted']=True
        audit.append((i,local[good][test].copy(),q[test].copy()))
        reports.append(report);prev=gray
    good=[0]+[r['frame'] for r in reports if r['accepted']]
    missing=[i for i in range(len(stems)) if i not in good]
    if len(good)>=max(3,int(len(stems)*.75)) and max(np.diff(good),default=1)<=4 and good[-1]>=len(stems)-2:
        times=np.array([float(s) for s in stems]);rotation=Slerp(times[good],Rotation.from_matrix(np.array([refined[stems[i]][:3,:3] for i in good])))
        for i in missing:
            if times[good[0]]<=times[i]<=times[good[-1]]:refined[stems[i]][:3,:3]=rotation(times[i]).as_matrix()
    else:
        return {s:np.array(poses[s],float).copy() for s in stems},reports
    # Preserve LiDAR yaw and metric translations; only correct observed tilt.
    for s in stems:
        raw=np.asarray(poses[s],float)
        correction=Rotation.from_matrix(raw[:3,:3].T@refined[s][:3,:3]).as_rotvec()
        correction[2]=0.
        refined[s][:3,:3]=raw[:3,:3]@Rotation.from_rotvec(correction).as_matrix()
    baseline=[];corrected=[]
    for i,local,q in audit:
        cam=cameras[i];K=np.asarray(cam['K']);R=np.asarray(cam['R']);t=np.asarray(cam['t']).reshape(3)
        errors=[]
        for sequence in (poses,refined):
            relative=np.linalg.inv(sequence[stems[i]])@sequence[stems[i-1]]
            xyz=(relative@np.c_[local,np.ones(len(local))].T).T[:,:3]
            camera=xyz@R.T+t;uv=camera@K.T
            errors.append(np.linalg.norm(uv[:,:2]/uv[:,2:3]-q,axis=1))
        baseline.extend(errors[0]);corrected.extend(errors[1])
    eligible=bool(baseline) and np.median(corrected)<.85*np.median(baseline) and np.percentile(corrected,90)<np.percentile(baseline,90)
    reports.append({'sequence_accepted':bool(eligible),'validation_points':len(baseline),'raw_median_px':float(np.median(baseline)) if baseline else None,'corrected_median_px':float(np.median(corrected)) if corrected else None,'raw_p90_px':float(np.percentile(baseline,90)) if baseline else None,'corrected_p90_px':float(np.percentile(corrected,90)) if corrected else None})
    if not eligible:return {s:np.array(poses[s],float).copy() for s in stems},reports
    return refined,reports
