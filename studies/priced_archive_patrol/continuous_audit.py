"""Verify polygon vertices independently by half-plane line intersections and latent-world search."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog
from independent import solve,panel
HERE=Path(__file__).resolve().parent
def corners(rows):
    coeff=np.array([r['coef'] for r in rows]);points=set()
    for line in coeff:
        h=np.vstack((coeff-line,np.array([[0,1,0],[.5,-1,0],[0,0,1],[16,0,-1]])))
        for a,b in combinations(h,2):
            matrix=np.stack((a[1:],b[1:]))
            if abs(np.linalg.det(matrix))<1.e-11:continue
            x=np.linalg.solve(matrix,-np.array([a[0],b[0]]))
            if np.min(h[:,0]+h[:,1:]@x)>-1.e-7:
                points.add((round(max(0,min(.5,x[0])),10),round(max(0,min(16,x[1])),10)))
    return points
def boot():
    global BANK,DATA
    BANK=panel('fit');DATA=json.loads((HERE/'envelope.json').read_bytes())
def check(job):
    service,d,f=job;rows=DATA[service]['planes'];v,_,q=solve(BANK,service,f,d,90)
    expect=defaultdict(list)
    for row in rows:
        b,s,n=row['coef'];expect[row['a']].append(b+d*s+f*n)
    diff=max(abs(min(vals)-q[a]) for a,vals in expect.items())
    true={a for a,c in q.items() if c-v<=2.e-8}
    got={a for a,values in expect.items() if min(values)-v<=2.e-8}
    return {'service':service,'d':d,'f':f,'max_error':diff,'same_weak_roots':got==true}
def minimax(z):
    p=np.array([row['coef'] for row in z['planes']])
    ends=np.array([p[:,0]+8*p[:,2],p[:,0]+8*p[:,2]+.5*p[:,1]])
    gaps=ends-ends.min(axis=1,keepdims=True);n=p.shape[0]
    lp=linprog(np.r_[np.zeros(n),1],A_ub=np.c_[gaps,-np.ones(2)],b_ub=[0,0],A_eq=[np.r_[np.ones(n),0]],b_eq=[1],bounds=[(0,None)]*(n+1),method='highs')
    assert lp.success
    return abs(lp.fun-z['minimax']['worst_regret'])
if __name__=='__main__':
    doc=json.loads((HERE/'envelope.json').read_bytes());jobs=[]
    for svc,z in doc.items():
        rows=z['planes'];points=corners(rows)
        for a in set(row['a'] for row in rows):points.update(corners([r for r in rows if r['a']==a]))
        jobs.extend((svc,x,y) for x,y in sorted(points))
    with ProcessPoolExecutor(6,initializer=boot) as pool:reports=list(pool.map(check,jobs))
    out={'declared_rectangle':[0,.5,0,16],'independent_vertices':len(reports),
         'largest_forced_value_error':max(r['max_error'] for r in reports),
         'all_weak_root_sets_equal':all(r['same_weak_roots'] for r in reports),
         'largest_minimax_lp_difference':max(minimax(s) for s in doc.values()),'vertices':reports}
    assert out['largest_forced_value_error']<1.e-7 and out['all_weak_root_sets_equal'] and out['largest_minimax_lp_difference']<1.e-7
    (HERE/'continuous_audit.json').write_text(json.dumps(out,indent=2)+'\n')
