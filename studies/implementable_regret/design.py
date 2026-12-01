"""Seal complete policies before opening any held-out terminal outcome."""
import json,hashlib
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
from engine import ROOT,PREV,CORNERS,SHIFTS,CONDITIONS,Oracle,coef_at,coord,game,merge,load

def vertices(planes):
    box=[np.array(v,float) for v in [[0,-1,0],[-.5,1,0],[0,0,-1],[-.5,0,1]]];out={}
    for i,one in enumerate(planes):
        hs=np.array(box+[one-x for j,x in enumerate(planes) if i!=j]);verts=[]
        for a,b in combinations(hs,2):
            mat=np.stack([a[1:],b[1:]]);det=np.linalg.det(mat)
            if abs(det)<1.e-12:continue
            xy=np.linalg.solve(mat,-np.array([a[0],b[0]]));
            if np.max(hs[:,0]+hs[:,1:]@xy)<=1.e-8:verts.append(coord(np.clip(xy,0,.5)))
        if verts:out[i]=sorted(set(verts))
    return out

def envelope(oracle,root):
    plans={}
    def insert(x):
        pid,c=oracle.get(x,root);k=tuple(np.round(c,9));n=len(plans);plans[k]=pid;return n!=len(plans)
    for x in CORNERS:insert(x)
    for _ in range(100):
        pi=list(plans.values());col=[np.array(oracle.policies[i]['coef']) for i in pi];cells=vertices(col);pts=sorted({v for poly in cells.values() for v in poly});added=False;dis=0
        for x in pts:
            delta=min(coef_at(c,x) for c in col)-oracle.value(x,root);dis=max(dis,delta);assert delta>=-1e-7
            if delta>1e-8: added=insert(x) or added
        if not added:assert dis<1e-7;break
    else:raise AssertionError('incomplete envelope')
    return [pi[i] for i in cells],dis

def uniform(oracle,which,allplanes):
    local=np.array([oracle.policies[i]['coef'] for i in which]);fac=[]
    for k in allplanes:
        rival=np.array(oracle.policies[k]['coef']);d=local-rival
        z=linprog([0,0,-1],A_ub=np.c_[-d[:,1:],np.ones(len(local))],b_ub=d[:,0],bounds=[(0,.5),(0,.5),(None,None)],method='highs');assert z.success;fac.append([-z.fun,*z.x[:2]])
    val,x,y=max(fac,key=lambda t:t[0]);return dict(regret=max(0,float(val)),witness=[x,y],common=val<=1.e-8)

def run():
    fit=load('fit');assert len(fit)==576;b=merge(fit);out={}
    for service,fee in CONDITIONS:
        oracle=Oracle(b,service,fee);names=list(oracle.at([.25,.25]));modes={a:game(oracle,a) for a in names};hulls={a:envelope(oracle,a) for a in names};globalh=hulls['*'][0]
        certs={a:uniform(oracle,pi,globalh) for a,(pi,err) in hulls.items() if a!='*'}
        for a,v in certs.items(): assert abs(v['regret']-(oracle.value(v['witness'],a)-oracle.value(v['witness'])))<1e-7
        anchors={str(tuple(float(v) for v in x)):oracle.get(x)[0] for x in SHIFTS};allpass=oracle.get((0.,0.),'pass')[0]
        entry=dict(service=service,fee=fee,games=modes,common_roots=certs,hulls={a:dict(active=ps,maximum_vertex_residual=err) for a,(ps,err) in hulls.items()},anchors=anchors,pass_policy=allpass,policies=oracle.policies)
        out[f'{service}/{fee}']=entry; print(service,fee,modes['*']['value'],[(a,round(v['regret'],3),round(modes[a]['value'],3)) for a,v in certs.items()],flush=True)
    (ROOT/'frozen_policies.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');files=[ROOT/'PROTOCOL.md',ROOT/'engine.py',ROOT/'design.py',ROOT/'frozen_policies.json',PREV/'model.py',PREV/'registry.py'];files+=sorted((PREV/'native/fit').glob('*/*.json'));(ROOT/'dispatch.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(ROOT.parent.parent))+'\n' for p in files))
if __name__=='__main__':run()
