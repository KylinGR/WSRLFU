"""Independent endpoint grids, coherent global completions and methods cross-check."""
import hashlib,json
from itertools import product
import numpy as np
from model import CONFIG,ROOT,generate,join,quantities

def vector_dp(graph,theta,action):
    v=[];points=np.atleast_2d(theta)
    for h,options in enumerate(graph):
        values=[arc.fixed+points@np.array(arc.sources)+sum(p*v[c] for p,c in arc.after) for arc in options]
        if h==len(graph)-1:return values[action]
        v.append(np.minimum.reduce(values))

def go():
    raw=(ROOT/'results.json').read_bytes(); data=json.loads(raw); src={(r['id'],r['method']):r for r in data['rows']};assert len(src)==53 and all(e['status'] in ('ran','predeclared_size_guard') for e in src.values());errs=[];merr=[];ne=[];noptimal=nlimit=0;witnesses=gridpoints=0
    for i in range(1,14):
        model=generate(i);fs,groups,weights,base=model;g=join(model);d=max(groups)+1;exact=src[i,'structured']['output'];gaps=exact['gaps'];wt=np.array(exact['witnesses']);p=np.random.default_rng(540011+i).uniform(size=(17,d));p=np.vstack([wt,p,np.ones(d)*.5,np.zeros(d),np.ones(d)])
        if d<=3:
            dense=np.array(list(product(np.linspace(0,1,17),repeat=int(d))))
            p=np.vstack((p,dense))
        # Use scalar updates per active coefficient; avoids large many-core GEMVs on the host.
        keys=[]
        for idx in range(2):
            values=vector_dp(g,p,idx)-vector_dp(g,p,1-idx);assert max(values)<gaps[idx]+1e-7;errs.append(abs(values[idx]-gaps[idx]));keys.append(values[idx]);gridpoints+=len(p);witnesses+=1
        for m in ('normal','milp'):
            row=src[i,m];n,nn=quantities(i)
            if row['status']=='predeclared_size_guard':
                assert (m=='normal' and (n>512 or n*n>100000)) or (m=='milp' and nn>400);continue
            if m=='normal':ne.extend(abs(np.array(gaps)-row['output']['gaps']));continue
            for j,z in enumerate(row['output']['solutions']):
                assert z['gap']<=gaps[j]+1e-7 and z['upper']>=gaps[j]-1e-7
                if z['status']==0:noptimal+=1;merr.append(abs(z['gap']-gaps[j]))
                else:assert z['status']==1;nlimit+=1
    assert max(errs+ne+merr)<1e-7
    out=dict(independent_plain_bellman_witnesses=witnesses,completion_direction_checks=gridpoints,max_witness_difference=max(errs),normal_form_directed_solves=len(ne),max_normal_difference=max(ne),proven_generic_mip_directions=noptimal,max_completed_mip_difference=max(merr),timed_out_mip_directions_with_valid_bounds=nlimit,results_sha256=hashlib.sha256(raw).hexdigest());(ROOT/'verification.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(out)
if __name__=='__main__':go()
