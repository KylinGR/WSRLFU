"""Exact small-state action search with a training-only joint observation model."""
from itertools import permutations,product
from functools import lru_cache
from pathlib import Path
import argparse,json,math
import numpy as np

H=Path(__file__).resolve().parent
TAGS='LRM'
ORDERS={'local_left':'LRM','local_right':'RLM','away_left':'MLR','away_right':'MRL'}
POLICIES=('contingent','same_first','query_blind','fixed_scan','evidence_graph','coverage','local_only','pass')
STATES=list(product('NUP',repeat=3))
ABSTAIN=12.;WRONG=20.;METER=2.
def iou(a,b):
    if a is None:return 0.
    s=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return s/max(1.,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-s)
def token(o):
    return 'P' if o['score']>=.70 else 'N' if o['score']<=.20 else 'U'
def contextual(o):
    t=token(o)
    if t!='P':return t
    cx=(o['box'][0]+o['box'][2])/(2*o['shape'][1]);return 'P'+str(min(2,int(3*cx)))
def valid(z,g):
    v=token(z)
    if v=='N':return g['ref']=='N'
    if v=='P':return g['ref']=='P' and any(iou(z['box'],b)>=.30 for b in g['qualifying'])
    return False
def claim(order,history):
    cert=[]
    for k in order:
        a=history.get(k)
        if a in ('N','P'):
            cert.append(k)
            if a=='P':return k,tuple(cert)
        else:return None,()
    return 'none',tuple(cert)
def legal(h):
    if 'M' in h:return []
    return [k for k in TAGS if k not in h]

def fit(rows):
    cs=('N','U','P0','P1','P2')
    joint=np.ones((len(cs),len(STATES)))*2/(len(cs)*len(STATES))
    counts={k:[1,2] for k in ('N','P')}
    for r in rows:
        ctxt=cs.index(contextual(r['obs']['F']));z=tuple(token(r['obs'][k]) for k in TAGS)
        joint[ctxt,STATES.index(z)]+=1
        for k in TAGS:
            v=token(r['obs'][k])
            if v in counts:
                counts[v][0]+=int(valid(r['obs'][k],r['gold'][k]));counts[v][1]+=1
    return dict(contexts=cs,joint=joint.tolist(),cert_ok={k:n/d for k,(n,d) in counts.items()},n_training=len(rows),
        thresholds=[.2,.7],path_cost_per_m=METER,read_cost=1,unsupported_cost=WRONG,defer_cost=ABSTAIN)
class Planner:
    def __init__(self,fit):
        self.fit=fit;self.j=np.asarray(fit['joint'])
        self.z=np.asarray(STATES);self.contexts=fit['contexts']
    def terminal(self,q,h):
        ans,cert=claim(ORDERS[q],h)
        if ans is None:return 'defer',ABSTAIN
        p=math.prod(self.fit['cert_ok'][h[k]] for k in cert)
        return ('submit',WRONG*(1-p)) if WRONG*(1-p)<=ABSTAIN else ('defer',ABSTAIN)
    def plan(self,cost):
        @lru_cache(None)
        def solve(q,ctx,state,allowed):
            h=dict(state); order=ORDERS[q]; terminal,v=self.terminal(q,h)
            actions={terminal:v}
            w=self.j[self.contexts.index(ctx)].copy()
            for k,out in state:w*=self.z[:,TAGS.index(k)]==out
            w/=w.sum()
            opts=legal(h)
            if allowed!='*':opts=[k for k in allowed if k in opts][:1]
            for k in opts:
                d=1+(cost if k=='M' else 0.)
                for out in 'NUP':
                    mass=w[self.z[:,TAGS.index(k)]==out].sum()
                    if mass:d+=mass*min(solve(q,ctx,tuple(sorted((*state,(k,out)))),allowed).values())
                actions[k]=float(d)
            return actions
        return solve
    def actor(self,query,context,distance,policy):
        # Cost is rounded to 5cm only inside the model; the scorer uses the
        # full odometry distance. The path cost is public before choosing.
        cost=round(distance*20)/20*METER;solve=self.plan(cost)
        weights=self.j.sum(axis=1);weights/=weights.sum()
        def choices(h,c=context,order=query,allowed='*'):
            return solve(order,c,tuple(sorted(h.items())),allowed)
        def best(d):return min(d,key=d.get)
        def forced_root(queries):
            # Non-adaptive first sensor is chosen independently of the purchased front
            # image. Later choices in this comparator are fully adaptive.
            acts=['defer',*TAGS]
            return min(acts,key=lambda a:sum(weights[i]*choices({},ctx,qq).get(a,ABSTAIN)
                for i,ctx in enumerate(self.contexts) for qq in queries)/len(queries))
        if policy=='same_first':f=forced_root((query,))
        if policy=='query_blind':
            # Same front receipt and terrain, same initial move for every job.
            acts=['defer',*TAGS]
            f=min(acts,key=lambda a:sum(choices({},context,qq).get(a,ABSTAIN) for qq in ORDERS))
        if policy=='fixed_scan':
            orderings=('LRM','RLM','LM','RM','M','LR','RL','L','R')
            fixed=min(orderings,key=lambda seq:sum(weights[i]*min(choices({},ctx,query,seq).values()) for i,ctx in enumerate(self.contexts)))
        def step(h):
            if policy in ('same_first','query_blind') and not h:return f
            if policy=='fixed_scan':return best(choices(h,allowed=fixed))
            if policy in ('evidence_graph','coverage','local_only','pass'):
                terminal,bill=self.terminal(query,h); ans,_=claim(ORDERS[query],h)
                if ans is not None:return terminal
                opts=legal(h)
                if policy=='local_only':opts=[k for k in opts if k!='M']
                if policy=='pass':opts=[k for k in opts if k=='M']
                # M consumes the ability to buy either origin-side camera.
                # A priority-indexed graph requests its most urgent unmet node.
                order=ORDERS[query]
                if policy=='coverage':order=''.join(k for k in order if k!='M')+'M'
                for k in order:
                    if k in opts:return k
                return 'defer'
            return best(choices(h))
        return step
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('inputs',nargs='+',type=Path);n=a.parse_args()
    rows=sorted([json.loads(l) for p in n.inputs for l in p.read_text().splitlines()],key=lambda r:r['id'])
    out=fit(rows);(H/'fit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['n_training'],out['cert_ok'])
