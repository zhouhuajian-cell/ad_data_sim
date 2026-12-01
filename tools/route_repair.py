"""Small explicit per-object repairs; preserve route geometry and speed."""
import copy
import math


def translated(placement, dx, dy):
    p=copy.deepcopy(placement);p['x']+=dx;p['y']+=dy
    if p.get('route'):p['route']=[[x+dx,y+dy] for x,y in p['route']]
    if not 2<=p['x']<=200 or abs(p['y'])>25:return None
    if any(not -80<=x<=500 or abs(y)>80 for x,y in p.get('route',[])):return None
    return p


def collision_score(plans):
    return sum(p['precheck']['collision_frames']+len(p['pair_conflicts'])+max(0,3-p['precheck']['total']) for p in plans)


def repair(placements, evaluate, max_trials=64):
    group=copy.deepcopy(placements);plans=evaluate(group);initial=collision_score(plans)
    if initial==0:return {'placements':None,'message':'当前路线已通过整段碰撞检查；沿道路直行会按当前clip位姿计算，手工路线保持原形状。','trials':0}
    score=initial;changes=[];trials=0
    offsets=[(0,sign*d) for d in (.3,.6,1.,1.5,2.) for sign in (-1,1)]+[(sign*d,0) for d in (1.,2.) for sign in (-1,1)]
    # Each object moves at most once. Other objects and every speed stay fixed.
    for _ in range(len(group)):
        bad=[i for i,p in enumerate(plans) if p['precheck']['collision_frames'] or p['pair_conflicts']]
        best=None
        for i in reversed(bad):
            if any(c['target']==i for c in changes):continue
            for dx,dy in offsets:
                if trials>=max_trials:break
                moved=translated(group[i],dx,dy)
                if moved is None:continue
                candidate=copy.deepcopy(group);candidate[i]=moved;trials+=1
                proposed=evaluate(candidate);cost=collision_score(proposed)
                if cost<score and (best is None or (cost,math.hypot(dx,dy))<best[0]):best=((cost,math.hypot(dx,dy)),candidate,proposed,{'target':i,'dx':dx,'dy':dy})
                if cost==0:break
            if best and best[0][0]==0:break
        if best is None:break
        (score,_),group,plans,change=best;changes.append(change)
        if score==0:return {'placements':group,'plans':plans,'changes':changes,'trials':trials}
    return {'placements':None,'trials':trials,'message':'在每对象2米内的小幅修正范围未找到整段无碰撞路线；保留原编辑结果，请调整相冲突对象的起点、路径点或速度。'}
