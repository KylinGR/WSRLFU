"""Rebuild published candidate witness vectors by bin-by-bin stable sorting and native 32-bit scoring."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

from optics import Gallery,read
from prepare import GROUPS


def packet(v,b):
    a=v.astype(np.float64).reshape(8,256)
    ends=np.stack((a.min(axis=1),a.max(axis=1)),axis=1)
    step=(ends[:,1]-ends[:,0])/((1<<b)-1)
    q=np.rint((a-ends[:,:1])/np.where(step==0,1,step)[:,None]).astype('u1')
    c=ends[:,:1]+step[:,None]*q
    norm=np.linalg.norm(a,axis=1);dist=np.linalg.norm(a-c,axis=1)
    binary=''.join(format(int(j),f'0{b}b') for j in q.ravel())
    payload=int(binary,2).to_bytes(2048*b//8,'big')+ends.astype('<f4').tobytes()+np.stack((norm,dist),axis=1).astype('<f8').tobytes()
    return payload,q


def alternate(v,x,b,sign):
    original,q=packet(v,b);y=v.copy()
    for block in range(8):
        for code in set(q[block]):
            group=list(np.flatnonzero(q[block]==code)+block*256)
            to=sorted(group,key=lambda i:x[i])
            vals=sorted((v[i] for i in group),reverse=sign<0)
            y[to]=vals
    if packet(y,b)[0]==original:return y
    chosen=v.copy()
    for i in range(8):
        maybe=chosen.copy();sl=slice(256*i,256*(i+1));maybe[sl]=y[sl]
        if packet(maybe,b)[0]==original:chosen=maybe
    return chosen


def validate(work,base,source,trace,effects):
    z=read(effects);g=Gallery(work);d=read(work/'test_jobs.json');book=sum((d[k] for k in GROUPS),[])
    tr=json.loads(gzip.decompress(trace.read_bytes()));raw={s:read(source/'source_members'/(s+'.json')) for s in {r[0] for r in book}}
    audit=Counter()
    for name,e in z['examples'].items():
        op,b,cache=name.split('/')[:3];b=int(b);idx=e['source_episode_index'];step=e['step']
        s,n,obj,start=book[idx];route=tr[f'{op}/0/full/cold'][idx]['events']
        assert route[step][:2]==[e['current'],e['next']]
        native=raw[s][e['current']];cand=native['faster_rcnn_proposals'];j=obj-1;coords=[cand[k][j] for k in (4,5,6,7)]
        stem=e['current'][:-4]+'_'+''.join(str(int(i)) for i in coords)+'.npy'
        feature=f'ActiveVisionDataset/{s}/cropped_object_proposals_faster_rcnn_bottlenecks/0/{stem}'
        x=g.vectors.get(feature);keys=g.keys(obj)
        orig={i:g.vectors.get(k) for i,k in enumerate(keys)}
        alt={**orig};before=e['native_score'];after=e['alternative_score'];sign=1 if after>before else -1
        for k,i in enumerate(e['altered_template_indices']):
            assert i not in e['exact_locked_indices']
            alt[i]=alternate(orig[i],x,b,sign)
            aa=packet(orig[i],b)[0];bb=packet(alt[i],b)[0]
            assert aa==bb and hashlib.sha256(aa).hexdigest()==e['unchanged_headers_sha256'][k]
            assert not np.array_equal(orig[i],alt[i])
            assert hashlib.sha256(alt[i].tobytes()).hexdigest()==e['alternative_vector_sha256'][k]
            audit['reencoded_alternatives']+=1
        get=lambda vv:.5*(cand[3][j]+max(float(np.clip(np.dot(x,v),-1,1)) for v in vv.values()))
        assert get(orig)==before and get(alt)==after and min(before,after)<e['cutoff']<=max(before,after)<e['report_cutoff']
        visits=Counter(r[0] for r in route[:step+1])
        action_order=['rotate_cw','rotate_ccw','forward','backward']
        cx=(coords[0]+coords[2])/2
        move='rotate_ccw' if cx<640 else ('rotate_cw' if cx>1280 else 'forward')
        for pref in ['forward',move]:
            rr=list(dict.fromkeys([pref,*action_order]))
            expect=min((visits[native[a]],rr.index(a),native[a]) for a in rr if native[a])[2]
            assert expect==e['next']
        audit['independently_reconstructed_opposite_tier_cases']+=1
    return dict(checks=audit,paired_receipt_sha256=hashlib.sha256(effects.read_bytes()).hexdigest(),
                trajectory_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','source','trace','tiers','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(validate(a.work,None,a.source,a.trace,a.tiers),indent=2,sort_keys=True)+'\n')
