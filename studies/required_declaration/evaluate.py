import argparse, json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np

A=('pass','wait','descend')


def loss(r,y):
    if not r['ok'] or y==-1:return 90
    return 0 if r['source'] and r['obs']==y==r['t'] else 180


def configure(trees,prior,mode):
    root=defaultdict(list)
    for tree in trees:
        r=tree['pass']
        root[r['lead'],r['front']].append((tree,prior if r['t'] else 1-prior))
    plans={}
    for h,group in root.items():
        def terminal(prefix,grp):
            best=None
            for a in A:
                classes=defaultdict(list)
                for tree,w in grp:classes[tree[prefix+a]['obs']].append((tree[prefix+a],w))
                pred={};cost=0
                for obs,worlds in classes.items():
                    ys=(0,1) if mode=='required' else (-1,0,1)
                    weight=1_000_000/90 if mode=='coverage' else 1.
                    risks=[sum(w*(r['time']+weight*loss(r,y)) for r,w in worlds) for y in ys]
                    k=int(np.argmin(risks));pred[obs]=ys[k];cost+=risks[k]
                if best is None or cost<best[0]:best=(cost,a,pred)
            return best
        direct=terminal('',group)
        parts=defaultdict(list)
        for tr,w in group:parts[tr['s_pass']['side']].append((tr,w))
        side={z:terminal('s_',grp) for z,grp in parts.items()}
        plans[h]=(sum(v[0] for v in side.values()) <direct[0]-1e-8,direct,side)
    return plans


def compute(fit,test):
    results={}
    for p in [.875,.5]:
        totals={}
        for mode in ['selective','required','blanket','coverage']:
            plans=configure(fit,p,mode);states=Counter();counts=Counter();firsts=Counter();weight=0;ls=0;time=0;open_old=0
            for tree in test:
                r=tree['pass'];sel,direct,side=plans[r['lead'],r['front']]
                w=(p if r['t'] else 1-p)/2;weight+=w
                if mode=='blanket':key='pass';act='pass';y=-1
                elif sel:
                    _,a,terminal=side[tree['s_pass']['side']]
                    key='s_'+a;act='side'
                    y=terminal.get(tree[key]['obs'],1 if mode=='required' else -1)
                else:
                    _,a,terminal=direct;key=a;act=a
                    y=terminal.get(tree[key]['obs'],1 if mode=='required' else -1)
                row=tree[key];l=loss(row,y);ls+=w*(row['time']+l);time+=w*row['time']
                st='failure' if not row['ok'] else 'open' if y==-1 else 'supported' if l==0 else 'wrong' if y!=row['t'] else 'correct_without_source'
                states[st]+=w;counts[st]+=1;firsts[act]+=1
                open_old+=int(st=='open' and row['ok'])
            totals[mode]=dict(loss=ls/weight,seconds=time/weight,states={s:v/weight for s,v in states.items()},counts=dict(counts),
                                   kept_ground_with_open_identity=open_old,firsts=dict(firsts))
        results[str(p)]=totals
    return results


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('fit',type=Path);a.add_argument('test',type=Path);a.add_argument('out',type=Path)
    o=a.parse_args();d=compute(json.loads(o.fit.read_bytes()),json.loads(o.test.read_bytes()))
    o.out.write_text(json.dumps(d,sort_keys=True,separators=(',',':'))+'\n')
    for k,v in d['0.875'].items():print(k,round(v['loss'],3),v['counts'],v['firsts'])
