"""Fit a path-specific empirical Bellman comparator and evaluate the calibrated policies."""
from collections import defaultdict,Counter
from itertools import product
from pathlib import Path
import json,sys,hashlib
import numpy as np
from plan import file_rows,source
HERE=Path(__file__).resolve().parent
DIRECT=('pass','wait','descend');PATHS=DIRECT+tuple('s_'+a for a in DIRECT)
def save(p,j):p.write_text(json.dumps(j,indent=2,sort_keys=True)+'\n')
def settings():return product(('hidden','informed','clean'),(.5,.875),(90,180,360))
def profiles(mode):return [0] if mode=='clean' else list(range(6))
def ctx(mode,j):return j if mode=='informed' else 0
def penalty(r,z,w):
    if not r['ok'] or z<0:return 90.
    return 0. if r['eligible'] and z==r['c'] else float(w)
def fit_path(rows,mode,prior,w):
    avail=profiles(mode);d={};cost={}
    for path in PATHS:
        for side in ((0,1) if path.startswith('s_') else (-1,)):
            batch=[r for r in rows if r['p']==path and r['side']==side]
            term={};total=mass=0
            groups=defaultdict(list)
            for r in batch:
                for j in avail:groups[ctx(mode,j),r['obs'][j]].append(r)
            for (phase,y),subset in groups.items():
                opts=[-1] if y<0 else [-1,y];values=[]
                for act in opts:
                    values.append(sum((prior if r['c'] else 1-prior)*penalty(r,act,w) for r in subset))
                term[f'{phase}/{y}']=opts[int(np.argmin(values))]
            for r in batch:
                for j in avail:
                    m=prior if r['c'] else 1-prior
                    z=term[f"{ctx(mode,j)}/{r['obs'][j]}"]
                    total+=m*(r['seconds']+penalty(r,z,w));mass+=m
            cost[path,side]=total/mass;d[path,side]=term
    if len({r['front'] for r in rows})!=1:raise ValueError('unseen front alias')
    root={path:cost[path,-1] for path in DIRECT}
    sides={s:min(PATHS[3:],key=lambda a:cost[a,s]) for s in (0,1)}
    allside=[r for r in rows if r['p']=='s_pass']
    share={s:sum((prior if r['c'] else 1-prior) for r in allside if r['side']==s)/
             sum((prior if r['c'] else 1-prior) for r in allside) for s in (0,1)}
    root['side']=sum(share[s]*cost[sides[s],s] for s in (0,1))
    a=min(root,key=root.get)
    bran={}
    for s in (0,1):
        k=sides[s] if a=='side' else a
        bran[str(s)]={'path':k,'terminal':{key:{'label':v,'new_model_rows':[]} for key,v in d[k,s if a=='side' else -1].items()},'side_rows':[]}
    return {'root':a,'side':bran,'front_rows':[],'root_cost':root}
def known_terminal(plan,mode,prior,w,truth_rows):
    return fit_path(truth_rows,mode,prior,w)
def path_stage():
    rows,_=file_rows('fit')
    save(HERE/'path_plans.json',{f'{m}/{p}/{w}':fit_path(rows,m,p,w) for m,p,w in settings()})
def evaluate(rows,plan,mode,p,w):
    worlds=defaultdict(dict)
    for r in rows:worlds[r['i'],r['g'],r['c']][r['p']]=r
    counts=Counter();weighted=Counter();f=profiles(mode);src=defaultdict(Counter);events=[]
    for (i,_,c),tr in worlds.items():
        sl=tr['s_pass']['side'] if plan['root']=='side' else 0
        path=plan['side'][str(sl)];r=tr[path['path']];assert r['front']==0
        for j in f:
            y=r['obs'][j];k=f'{ctx(mode,j)}/{y}'
            decl=path['terminal'].get(k,{'label':-1,'new_model_rows':[]});z=decl['label']
            assert z<0 or y==z
            price=penalty(r,z,w)
            status='motion_failure' if not r['ok'] else 'unknown' if z<0 else 'supported' if not price else 'wrong' if z!=c else 'correct_unsupported'
            m=(p if c else 1-p);cnt=src[str(c)]
            counts[status]+=1;cnt[status]+=1;cnt['N']+=1
            weighted[status]+=m;weighted['all']+=m
            state=len(plan['front_rows'])+len(path['side_rows'])+len(decl['new_model_rows'])
            counts['late_queries']+=len(decl['new_model_rows']);weighted['model_rows']+=m*state
            weighted['loss']+=m*(r['seconds']+price);weighted['seconds']+=m*r['seconds'];weighted['penalty']+=m*price
            weighted['named_if_observed']+=m*(y>=0);counts['raw_wrong_on_selected']+=int(y>=0 and y!=c and r['eligible'])
            counts['raw_wrong_rejected']+=int(y>=0 and y!=c and z<0 and r['eligible'])
            events.append((i,sl,c,j,path['path'],z,status))
    array={k:float(t/weighted['all']) for k,t in weighted.items() if k!='all'}
    return {'unweighted_counts':dict(counts),'by_class':{k:dict(v) for k,v in src.items()},'mean':array,
            'root':plan['root'],'cases':len(events),'trace_sha256':hashlib.sha256(json.dumps(events).encode()).hexdigest()}
def raw_table(rows,labels):
    out=defaultdict(Counter)
    for r in rows:
        for k,z in enumerate(r['obs']):
            status='missing' if z<0 else 'correct' if r['c']==z and r['eligible'] else 'wrong' if r['eligible'] else 'named_without_source'
            tag=labels[k]+'/'+('qualified' if r['eligible'] else 'unqualified')
            out[tag][status]+=1
    return {a:dict(b) for a,b in out.items()}
def test_stage():
    lock=json.loads((HERE/'assessment_lock.json').read_bytes())
    assert all(hashlib.sha256((HERE/k).read_bytes()).hexdigest()==v for k,v in lock['files'].items())
    allow=json.loads((HERE/'fit_plans.json').read_bytes());emp=json.loads((HERE/'path_plans.json').read_bytes())
    rows,labels=file_rows('test')
    out={}
    for m,p,w in settings():
        k=f'{m}/{p}/{w}';z=allow[k];cmp={}
        for a,q in {**z['plans'],'path_specific':emp[k]}.items():cmp[a]=evaluate(rows,q,m,p,w)
        cmp['identical_replay']=cmp['partial']['trace_sha256']==cmp['full']['trace_sha256']
        cmp['min_robust']=z['min_robust'];cmp['min_ordinary']=z['min_ordinary'];out[k]=cmp
    key=out['hidden/0.875/180'];ac=key['partial'];raw=raw_table(rows,labels)
    conditions={'observed_qualified_candidate_errors':sum(v.get('wrong',0) for tag,v in raw.items() if tag.endswith('/qualified'))>0,
                'same_root':ac['root']==key['full']['root'],'proper_subset':key['min_robust']<4,
                'zero_heldout_gap':abs(ac['mean']['loss']-key['full']['mean']['loss'])<1e-8}
    save(HERE/'results.json',{'paired_layouts':60,'raw_readouts':raw,'conditions':conditions,
                               'joint':all(conditions.values()),'conditions_by_setting':out})
if __name__=='__main__':
    if sys.argv[1]=='fit-path':path_stage()
    elif sys.argv[1]=='test':test_stage()
    else:raise ValueError('fit-path or test')
