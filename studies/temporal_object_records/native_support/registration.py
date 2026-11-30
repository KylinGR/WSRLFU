"""Independently match the registration camera RGB-D channel without reading candidate views."""
from collections import Counter
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import numpy as np,cv2,argparse,json,hashlib
cv2.setNumThreads(1)
K=(157.3245865,120.0802295,286.441384,271.36999)
def raw(f,ofs):
    off,n=ofs;f.seek(off);b=f.read(n);assert len(b)==n;return b
def features(f,packet,sift):
    source=packet['offsets']
    rgb=cv2.imdecode(np.frombuffer(raw(f,source['intensity']),np.uint8),cv2.IMREAD_GRAYSCALE);depth=cv2.imdecode(np.frombuffer(raw(f,source['depth']),np.uint8),cv2.IMREAD_UNCHANGED)
    assert rgb.shape==depth.shape and depth.dtype==np.uint16
    k,d=sift.detectAndCompute(rgb,None);xy=np.array([q.pt for q in k],dtype=float).reshape(-1,2);p=np.rint(xy).astype(int);yp=np.clip(p[:,1],0,depth.shape[0]-1);xp=np.clip(p[:,0],0,depth.shape[1]-1)
    z=depth[yp,xp].astype(float)/6553.5;cx,cy,fx,fy=K;pts=np.column_stack([(xy[:,0]-cx)*z/fx,(xy[:,1]-cy)*z/fy,z])
    return xy,pts,d if d is not None else np.empty((0,128),np.float32)
def rigid(a,b):
    ca=a.mean(0);cb=b.mean(0);u,_,vt=np.linalg.svd((a-ca).T@(b-cb));rot=vt.T@u.T
    if np.linalg.det(rot)<0:vt[-1]*=-1;rot=vt.T@u.T
    tr=cb-ca@rot.T;return rot,tr
def accepted(old,new):
    x,a,desc=old;y,b,other=new
    if len(desc)<2 or len(other)<2:return None
    mat=cv2.BFMatcher(cv2.NORM_L2)
    def ratio(u,v):return {x.queryIdx:x.trainIdx for x,y in mat.knnMatch(u,v,k=2) if x.distance<.78*y.distance}
    l=ratio(desc,other);r=ratio(other,desc)
    pairs=[(i,j) for i,j in l.items() if r.get(j)==i and .35<=a[i,2]<=6 and .35<=b[j,2]<=6]
    if len(pairs)<18:return None
    pairs=sorted(pairs,key=lambda ij:(x[ij[0],0],x[ij[0],1],ij));il,ir=np.array(pairs).T;a=a[il];b=b[ir];x=x[il];y=y[ir]
    verify=np.arange(len(a))%3==0;train=~verify
    ai,bi=a[train],b[train];rng=np.random.default_rng(1848711)
    best=None
    for _ in range(96):
        ids=rng.choice(len(ai),3,replace=False);rot,t=rigid(ai[ids],bi[ids]);err=np.linalg.norm(ai@rot.T+t-bi,axis=1);n=(err<=.045).sum()
        score=(n,-float(np.minimum(err,.045).sum()))
        if best is None or score>best[0]:best=(score,err<=.045)
    if best[0][0]<12:return None
    rot,t=rigid(ai[best[1]],bi[best[1]]);errors=np.linalg.norm(a@rot.T+t-b,axis=1);ins=errors<=.045;m=ins&train;v=ins&verify
    angular=float(np.degrees(np.arccos(np.clip((np.trace(rot)-1)/2,-1,1))));trans=float(np.linalg.norm(t))
    if m.sum()<12 or v.sum()<6 or m.sum()/train.sum()<.4 or v.sum()/verify.sum()<.4 or trans>.35 or angular>18:return None
    if any(np.any(np.ptp(pts[ins],axis=0)<[80,60]) for pts in (x,y)):return None
    return dict(matches=len(a),fit_n=int(m.sum()),audit_n=int(v.sum()),fit_total=int(train.sum()),audit_total=int(verify.sum()),translation_m=trans,rotation_deg=angular,heldout_median_error_m=float(np.median(errors[v])),fit_median_error_m=float(np.median(errors[m])),old_feature_extent=np.ptp(x[ins],axis=0).tolist(),new_feature_extent=np.ptp(y[ins],axis=0).tolist(),rot=rot.tolist(),t=t.tolist())
def build(index,tar):
    sift=cv2.SIFT_create(nfeatures=650);cache={}
    with tar.open('rb') as f:
        for key,rec in index.items():cache[key]=[features(f,p,sift) for p in rec['packets']]
    output={}
    for period in ('3','2'):
        paired=[];matches=[];cnt=Counter()
        for key,old in index.items():
            if old['session']!='1':continue
            target=period+key[1:]
            if target not in index:continue
            new=index[target];O=cache[key];N=cache[target]
            cnt['common_room_pass_pairs']+=1;cnt['old_candidate_stations']+=len(O);cnt['new_candidate_stations']+=len(N)
            cnt['all_cross_session_comparisons']+=len(O)*len(N);w=np.zeros((len(O),len(N)));vals={}
            for i,oo in enumerate(O):
                for j,nn in enumerate(N):
                    m=accepted(oo,nn)
                    if m:
                        vals[i,j]=m;w[i,j]=10000+min(300,m['fit_n']+m['audit_n'])-m['translation_m']
            cnt['passed_rigid_checks_before_one_to_one']+=len(vals)
            ii,jj=linear_sum_assignment(-w)
            for i,j in zip(ii,jj):
                if w[i,j]<=0:continue
                elapsed=(new['packets'][j]['time']-old['packets'][i]['time'])/10_000_000
                if elapsed<3600:continue
                matches.append({'old_record':key,'new_record':target,'room':old['room'],'old_i':int(i),'new_i':int(j),'elapsed_s':elapsed,**vals[i,j]})
            paired.append(dict(room=old['room'],pass_number=old['pass'],old_candidates=len(O),new_candidates=len(N),passed_edges=len(vals),matched=sum(w[i,j]>0 for i,j in zip(ii,jj)).item() if len(ii) else 0))
        opportunities=[]
        for current in sorted({v['new_record'] for v in matches}):
            here=sorted([q for q in matches if q['new_record']==current],key=lambda q:q['new_i'])
            options=[]
            for ix,early in enumerate(here):
                for late in here[ix+1:]:
                    A=index[current]['packets'][early['new_i']];B=index[current]['packets'][late['new_i']]
                    xy=float(np.linalg.norm(np.asarray(A['pose'][:2])-np.asarray(B['pose'][:2])))
                    yaw=float(abs(np.degrees(np.arctan2(np.sin(A['pose'][3]-B['pose'][3]),np.cos(A['pose'][3]-B['pose'][3])))))
                    dt=(B['time']-A['time'])/1e7
                    if dt>=1 and (xy>=.35 or yaw>=25):options.append((dt,xy,yaw,early,late))
            if options:
                dt,xy,yaw,early,late=max(options,key=lambda x:(x[0],x[1],x[2]))
                opportunities.append(dict(room=early['room'],target_record=current,prior_record=early['old_record'],old_indices=[early['old_i'],late['old_i']],new_indices=[early['new_i'],late['new_i']],elapsed_within_patrol_s=dt,net_metres=xy,net_yaw_deg=yaw))
        output['1to'+period]=dict(counts=dict(cnt),recordings=paired,matches=matches,opportunities=opportunities)
    return output
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('index',type=Path);p.add_argument('tar',type=Path);p.add_argument('out',type=Path);a=p.parse_args();v=build(json.loads(a.index.read_bytes()),a.tar);a.out.write_text(json.dumps(v,indent=2)+'\n')
