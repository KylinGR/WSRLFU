"""Continuous secondary fee/demand envelopes from the sealed Go2 motor branches."""
from pathlib import Path
from itertools import product
import json
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'matched_station_move'
sys.path.insert(0,str(SOURCE))
from policy import CELLS, policy_values

FIT=json.loads((SOURCE/'fit.json').read_text())
C,K,P=FIT['neutral_c'],FIT['neutral_K'],FIT['p']
SIGNS=np.array([1,-1,-1,1])
CORNERS=list(product((0,1),repeat=4))
ANCHORS=(0,.025,P,.10,.25,.50,.75,1.)
EPS=1e-10

def load(split):
    files=sorted((SOURCE/(split+'_raw')).glob('*.json'))
    data=[json.loads(f.read_text()) for f in files]
    idx=np.arange(len(data))%3
    names,blocks=[],[]
    for geom,contract in CELLS:
        n,v=policy_values(data,geom,contract)
        features=np.stack([v[:,:,:,1],1-v[:,:,:,2],v[:,:,:,6]+v[:,:,:,7],v[:,:,:,8]],axis=-1)
        blocks.append(features)
        names.append(n)
    return names, blocks, idx

def unit_differences(rows):
    # Terrain, early rule, pass rule, has request, feature.
    parts=[m[:,2:,None,:,:]-m[:,None,:2,:,:] for m in rows]
    return np.concatenate([v.reshape(v.shape[0],-1,2,4) for v in parts],axis=1)

def simultaneous_band(rows,height):
    v=unit_differences(rows)
    rng=np.random.default_rng(1260400001)
    weights=np.zeros((6000,len(height)))
    strata=[np.flatnonzero(height==j) for j in range(3)]
    for ix in strata:
        weights[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),6000)/(3*len(ix))
    weights-=1/len(height)
    maxima=np.zeros(len(weights))
    cache={}
    for p,f,s,l in CORNERS:
        z=v[:,:,p]@np.array([1,300*f,C*s,K*l/2])
        se=np.sqrt(sum(z[ix].var(0,ddof=1)/len(ix) for ix in strata))/3
        # Exact duplicate columns give the same maximum; dropping them only reduces runtime.
        _,ix=np.unique(np.round(z.T,12),axis=0,return_index=True)
        ix=ix[se[ix]>EPS]
        if len(ix):
            maxima=np.maximum(maxima,np.max(np.abs(weights@z[:,ix])/se[ix],axis=1))
        cache[p,f,s,l]=se
    crit=float(np.quantile(maxima,.95,method='higher'))
    return {key:crit*se for key,se in cache.items()},crit

def interpolated_radii(corner,F,s,l):
    norm=[F/300,s/C,2*l/K]
    pairs=[]
    for q in (0,1):
        rad=0
        for key in product((0,1),repeat=3):
            w=np.prod([r if bit else 1-r for r,bit in zip(norm,key)])
            rad+=w*corner[(q,*key)]
        pairs.append(rad)
    return np.stack(pairs,axis=-1)

def crossing(x):
    # All zero crossings between the endpoints of one or more affine functions.
    x=x.reshape(-1,2)
    diff=x[:,0]-x[:,1]
    eligible=np.abs(diff)>EPS
    rt=x[eligible,0]/diff[eligible]
    return rt[(rt>EPS)&(rt<1-EPS)]

def low_envelope(z):
    # Stable deterministic tie choice, and exact (up to endpoint rounding) active-rule changes.
    groups=[(i,j) for i in range(len(z)) for j in range(i)]
    roots=crossing(np.array([z[i]-z[j] for i,j in groups])) if groups else []
    t=sorted({0.,1.,*np.round(roots,12)})
    spans=[]
    for left,right in zip(t,t[1:]):
        p=(left+right)/2
        k=int(np.argmin(np.round((1-p)*z[:,0]+p*z[:,1],12)))
        if spans and spans[-1][2]==k:
            spans[-1][1]=right
        else:
            spans.append([left,right,k])
    return spans

def strict_ranges(diff,signs):
    roots=sorted({0.,1.,*np.round(np.concatenate([crossing(z) for z in diff]),12)})
    def check(p):
        vals=[np.min(np.max((1-p)*d[:,:,0]+p*d[:,:,1],axis=1)) for d in diff]
        return np.array(vals)*signs
    ranges=[]
    for left,right in zip(roots,roots[1:]):
        if min(check((left+right)/2))<=EPS:
            continue
        if ranges and ranges[-1][1]==left and min(check(left))>EPS:
            ranges[-1][1]=right
        else:
            ranges.append([left,right])
    return ranges

def evaluate(split):
    names,rows,height=load(split)
    mean=[r.mean(0) for r in rows]
    shapes=[len(n)-2 for n in names]
    corner,crit=simultaneous_band(rows,height) if split=='test' else (None,None)
    runs=[]
    for F,s,l in product((0,30,120,300),(0,C/2,C),(0,K/4,K/2)):
        cell_cost=[m@np.array([1,F,s,l]) for m in mean]
        diffs=[z[2:,None,:]-z[None,:2,:] for z in cell_cost]
        ranges=strict_ranges(diffs,SIGNS)
        conf=None
        bands=None
        if corner:
            r=interpolated_radii(corner,F,s,l)
            cuts=2*np.cumsum(shapes)[:-1]
            radii=[x.reshape(n,2,2) for n,x in zip(shapes,np.split(r,cuts,axis=0))]
            # A lower confidence bound on margin for the + inequalities, upper for -.
            directed=[d-sign*rad for d,sign,rad in zip(diffs,SIGNS,radii)]
            conf=strict_ranges(directed,SIGNS)
            bands=[(d-rad,d+rad) for d,rad in zip(diffs,radii)]
        anchors=[]
        for p in ANCHORS:
            def margin(d):
                return float(np.min(np.max((1-p)*d[:,:,0]+p*d[:,:,1],axis=1)))
            anchors.append({'p':p,'margins':[margin(d) for d in diffs],
                            'simultaneous_bands':[[margin(lo),margin(hi)] for lo,hi in bands] if bands else None})
        active=[]
        for policy,z in zip(names,cell_cost):
            pp=low_envelope(z[:2]);ss=low_envelope(z[2:])
            active.append({'pass':[[a,b,policy[i]] for a,b,i in pp],
                           'start':[[a,b,policy[2+i]] for a,b,i in ss]})
        # Full endpoint costs, with names, recover all signs including isolated ties.
        runs.append({'failure_penalty':F,'scan_fee':s,'lift_leg_fee':l,
                     'strict_open_ranges':ranges,'simultaneous_open_ranges':conf,
                     'anchors':anchors,'active_rules':active,
                     'action_cost_endpoints':[z.tolist() for z in cell_cost]})
    return {'split':split,'n':len(height),'cells':CELLS,'policy_names':names,
            'crit_95':crit,'settings':runs}

def main():
    for split in ('fit','test'):
        out=evaluate(split)
        (HERE/('motor_'+split+'.json')).write_text(json.dumps(out,separators=(',',':'))+'\n')
        for run in out['settings']:
            if run['scan_fee']==0 and run['lift_leg_fee']==0:
                print(split,run['failure_penalty'],run['strict_open_ranges'],run['simultaneous_open_ranges'])
        print('critical',out['crit_95'])

if __name__=='__main__':
    main()
