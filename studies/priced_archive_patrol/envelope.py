"""Continuous source-uncertainty/fee polygons from complete causal policy planes."""
from functools import lru_cache
import json
from itertools import combinations
import numpy as np
from model import Planner,merge,load,HERE,MOTORS,SERVICES
EPS=1.e-8
RECT=[[0.,0.],[.5,0.],[.5,16.],[0.,16.]]
def evaluate_plane(ref,x):
    b,d,n=ref['coef'];return b+d*x[0]+n*x[1]
def key(x):return tuple(round(float(v),10) for v in x)
def clip(vertices,coef):
    if not vertices:return []
    b,d,n=coef
    new=[]
    for j,v in enumerate(vertices):
        z=vertices[(j+1)%len(vertices)];left=b+v[0]*d+v[1]*n;right=b+z[0]*d+z[1]*n
        if left<=EPS:new.append(v)
        if left*right<0 and ((left < -1.e-10 and right>1.e-10) or (right < -1.e-10 and left>1.e-10)):
            t=left/(left-right)
            new.append([v[k]+t*(z[k]-v[k]) for k in (0,1)])
    return list({key(v):v for v in new}.values())
def cells(planes):
    regions=[]
    for j,line in enumerate(planes):
        polygon=RECT
        for other in planes:
            polygon=clip(polygon,np.asarray(line['coef'])-np.asarray(other['coef']))
            if not polygon:break
        if polygon:regions.append((j,polygon))
    return regions
def policy_plane(p,a):
    @lru_cache(None)
    def follow(st,act):
        if act in MOTORS:
            sig,r,s,l,u=st;time,seen,bad=p.table[sig is not None,r,s,sig,act]
            _,sign=p.leaf(st,act)
            change=(p.wrong*bad-p.omit*seen)[:,np.array(sign)].sum(axis=1)
            bit=l if act=='descend' else u
            pro0=.5 if bit<0 else bit
            slope=0 if bit<0 else 1-2*bit
            diff=change[1]-change[0]
            return np.array([time+p.omit+change[0]+pro0*diff,slope*diff,0.])
        new=np.zeros(3);new[2]=act.startswith('read')
        for prob,t in p.children(st,act):new+=prob*follow(t,p.dp(t)[1])
        return new
    return follow(p.root,a).tolist()
def enumerate_all(bank,service):
    @lru_cache(None)
    def oracle(point):
        d,f=point;p=Planner(bank,service,f,d);root=p.dp(p.root)[2];allp={}
        for a,v in root.items():
            plane={'a':a,'coef':policy_plane(p,a),'anchor':list(point)}
            assert abs(v-evaluate_plane(plane,point))<EPS
            allp[a]=plane
        return root,allp
    def pool_for(a):
        pool={}
        def insert(point):
            line=oracle(key(point))[1][a];k=key(line['coef'])
            if k not in pool:pool[k]=line;return True
            return False
        for corner in RECT:insert(corner)
        while True:
            planes=list(pool.values());polygons=cells(planes)
            points={key(x) for _,poly in polygons for x in poly};more=False
            for x in sorted(points):
                expected=min(evaluate_plane(p,x) for p in planes);actual=oracle(x)[0][a]
                if expected-actual>EPS:more=insert(x) or more
                assert actual<=expected+EPS
            if not more:break
        residual=max(abs(min(evaluate_plane(row,x) for row in planes)-oracle(x)[0][a]) for x in points)
        rng=np.random.default_rng(91731)
        check=max(abs(min(evaluate_plane(row,x) for row in planes)-oracle(key(x))[0][a]) for x in rng.random((30,2))*[.5,16])
        assert max(residual,check)<1.e-7
        return planes,{'vertex_residual':residual,'random_residual':check,'vertices':len(points)}
    names=oracle((0.,0.))[0].keys();allplanes=[];audit={}
    for a in names:
        planes,audit[a]=pool_for(a);allplanes.extend(planes)
    global_cells=cells(allplanes)
    for j,poly in global_cells:allplanes[j]['polygon']=poly
    return {'planes':allplanes,'checked':audit,'oracle_calls':oracle.cache_info().misses}
def cross_section(info,fee=8.):
    planes=info['planes']
    def opt(x):
        val=min(evaluate_plane(row,(x,fee)) for row in planes)
        winners=[k for k,row in enumerate(planes) if evaluate_plane(row,(x,fee))<=val+EPS]
        return val,winners
    x_vals={0.,.5}
    for i,j in combinations(range(len(planes)),2):
        a,b=planes[i]['coef'],planes[j]['coef'];s=a[1]-b[1]
        if abs(s)<EPS:continue
        x=(b[0]+fee*b[2]-a[0]-fee*a[2])/s
        if 0<x<.5 and i in opt(x)[1] and j in opt(x)[1]:x_vals.add(round(x,12))
    xs=sorted(x_vals);segments=[];endpoints=[]
    def summarize(x):return sorted({planes[k]['a'] for k in opt(x)[1]})
    for x in xs:endpoints.append([x,summarize(x)])
    for a,b in zip(xs,xs[1:]):
        acts=summarize((a+b)/2)
        if segments and acts==segments[-1][2]:segments[-1][1]=b
        else:segments.append([a,b,acts])
    start,end=opt(0)[0],opt(.5)[0];slope=2*(end-start)
    xstar=max(xs,key=lambda x:opt(x)[0]-start-x*slope);v,ids=opt(xstar)
    order=sorted(ids,key=lambda k:planes[k]['coef'][1])
    lo,hi=order[0],order[-1]
    sl,sh=planes[lo]['coef'][1],planes[hi]['coef'][1]
    regret=v-start-xstar*slope
    # A globally affine value can choose any single policy that attains both endpoints.
    if regret<EPS:
        support=next(k for k in range(len(planes)) if abs(evaluate_plane(planes[k],(0,fee))-start)<EPS and abs(evaluate_plane(planes[k],(.5,fee))-end)<EPS)
        mix=[(support,1.)]
    else:
        assert sl<=slope+EPS and slope<=sh+EPS
        if sh-sl<EPS:mix=[(lo,1.)]
        else:mix=[(lo,(sh-slope)/(sh-sl)),(hi,(slope-sl)/(sh-sl))]
    margin=lambda x:sum(w*evaluate_plane(planes[k],(x,fee)) for k,w in mix)-opt(x)[0]
    err=max(margin(x) for x in xs)
    assert abs(err-regret)<EPS and min(margin(x) for x in xs)>-EPS
    return {'fee':fee,'segments_with_weak_optima':segments,'vertices_and_weak_optima':endpoints,
            'minimax':{'interval':[0,.5],'worst_regret':regret,'least_favorable_mean':xstar,
                       'complete_policy_mix':[{'plane':k,'weight':w,'anchor':planes[k]['anchor'],'forced_first':planes[k]['a']} for k,w in mix if w>EPS],
                       'verified_worst_regret':err,'endpoint_regrets':[margin(0),margin(.5)]}}
if __name__=='__main__':
    model=merge(load('fit'));output={}
    for service in SERVICES:
        data=enumerate_all(model,service);data.update(cross_section(data));output[service]=data
        print(service,len(data['planes']),data['oracle_calls'],data['minimax'],flush=True)
    (HERE/'envelope.json').write_text(json.dumps(output,indent=2)+'\n')
