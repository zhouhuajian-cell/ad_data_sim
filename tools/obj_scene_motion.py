"""Shared, cached OBJ ego motion. LiDAR translation is never rescaled."""
import hashlib
import json
import os
import uuid
import numpy as np


def visual_cache_path(path):
    return os.path.splitext(path)[0]+'.obj_visual_v1.json'


def compute_obj_poses(root, stems, cache_path):
    from obj_clip_trajectory import compute_kiss_poses
    poses, mode = compute_kiss_poses(root, stems, cache_path=cache_path)
    try:
        import fcntl
        from label_gate import list_clip_frames, load_frame_labels
        from lidar_depth_core import load_points
        from obj_visual_pose import refine_sequence
        frames_by_stem={os.path.splitext(os.path.basename(im))[0]:(im,xml) for im,xml in list_clip_frames(root)}
        frames=[frames_by_stem[s] for s in stems]
        labels=[load_frame_labels(root,xml_path=xml) for im,xml in frames]
        digest=hashlib.sha256(b'obj_visual_tilt_v1')
        for s,(im,xml),label in zip(stems,frames,labels):
            digest.update(np.asarray(poses[s],dtype=np.float64).tobytes())
            for path in (im,label['xml_path'],os.path.join(root,'lidar_hs_pandar128_topmiddle',s+'.bin')):
                stat=os.stat(path);digest.update(str((path,stat.st_size,stat.st_mtime_ns)).encode())
        fingerprint=digest.hexdigest();target=visual_cache_path(cache_path)
        with open(target+'.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:
                saved=json.load(open(target,encoding='utf8'))
            except (OSError,ValueError):saved={}
            if saved.get('fingerprint')!=fingerprint:
                # Only one scan is resident at once; avoid keeping all 50 clouds.
                class Clouds:
                    def __getitem__(self,s):
                        return load_points(os.path.join(root,'lidar_hs_pandar128_topmiddle',s+'.bin'))[:,:3]
                cameras=[label['camera'] for label in labels]
                refined,reports=refine_sequence([im for im,x in frames],poses,stems,cameras,Clouds())
                accepted=bool(reports and reports[-1].get('sequence_accepted'))
                saved={'fingerprint':fingerprint,'accepted':accepted,'raw_cache':cache_path,'reports':reports,
                       'poses':{s:np.asarray(p).tolist() for s,p in refined.items()}}
                tmp=target+'.'+uuid.uuid4().hex+'.tmp'
                with open(tmp,'w',encoding='utf8') as f:json.dump(saved,f)
                os.replace(tmp,target)
            if saved.get('accepted'):
                refined={s:np.asarray(saved['poses'][s],float) for s in stems}
                for s in stems:
                    if not np.array_equal(refined[s][:3,3],np.asarray(poses[s])[:3,3]):
                        raise ValueError('visual refinement changed LiDAR translation')
                return refined,mode+'_visual_tilt'
            print('[OBJ-MOTION] visual constraints rejected; using original LiDAR pose',flush=True)
    except Exception as exc:
        print('[OBJ-MOTION] visual constraints unavailable; using LiDAR:',str(exc)[:160],flush=True)
    return poses,mode
