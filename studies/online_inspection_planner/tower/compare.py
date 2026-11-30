"""Root-sampling online PO-UCT and exact same-model value, with independent motor prices."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from itertools import product
from collections import defaultdict
import argparse,hashlib,json,statistics,sys,time
import numpy as np
PTH=Path(__file__).resolve().parent;MAIN=PTH.parent;T=MAIN.parent/'priority_patrol'
sys.path.insert(0,str(MAIN))
from model import PublicNode
from upstream import Online,stream,O,pom
sys.path.insert(0,str(T))
from contracts import ORDERS,observations,reply,physical_answer
O.update({i:pom.SimpleObservation(i) for i in range(64)})
CELLS=list(product(('up','down'),('lowest','highest')))
BUDGETS=(128,1024,8192);Q=.25
def save(name,x):(PTH/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def read(p):return json.loads(p.read_bytes())
def fit():
    paths=sorted((PTH/'fit_raw').glob('layout_*.json'));assert len(paths)==60
    cost={};worlds=[];hashes={}
    for f in paths:
        doc=read(f);worlds.append(doc['config']['world'])
        assert doc['config']['seed']==1343100001+len(worlds)-1 and f.with_suffix('.npz').is_file()
        hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    assert len(set(worlds))==60
    for d in ('up','down'):
        means={};service={}
        for tag in ('early','pass','return'):
            rs=[read(f)['rows'][d+'_'+tag] for f in paths]
            means[tag]=statistics.fmean(r['seconds']+120*(not r['service']) for r in rs)
            service[tag]=sum(r['service'] for r in rs)
        cost[d]=dict(a=means['early']-means['pass'],b=means['return']-means['pass'],mean_physical_bills=means,services=service)
    save('fit.json',dict(layouts=60,cost=cost,json_sha256=hashes))

def origin(d):return 1 if d=='up' else 3
def key(word,floors):
    return sum(((word>>(2*(num-1)))&3)*(4**i) for i,num in enumerate(floors))
def floors(d):return (2,3) if d=='up' else (2,1)

class TowerModel:
    def __init__(self,cell):
        d,priority=CELLS[cell];p=read(PTH/'fit.json')['cost'][d];order=ORDERS[priority]
        self.nodes={};n=PublicNode((),{w:1/64 for w in range(64)});self.nodes[()]=n;self.root=n
        n.actions=('D','A');n.rollout='D';self.root_prices={};self.best_late={}
        for act in n.actions:
            paid=p['a'] if act=='A' else 0.;fs=(1,2,3) if act=='A' else floors(d)
            n.children[act]={};n.paths[act]={};groups=defaultdict(list)
            for w in range(64):
                o=key(w,fs);groups[o].append(w)
                n.paths[act][w]=((1-Q,-1,paid),(Q,o,paid))
            rootvalue=paid
            for o,ws in groups.items():
                h=((act,o),);ch=PublicNode(h,{w:1/len(ws) for w in ws});self.nodes[h]=ch
                known=len({physical_answer(w,order) for w in ws})==1
                ch.actions=('F',) if known or act=='A' else ('F','B')
                ch.rollout='B' if 'B' in ch.actions else 'F';ch.children={a:{} for a in ch.actions}
                prices={'F':0. if known else 120.,'B':p['b']}
                assert known or act=='D'
                ch.paths={a:{w:((1.,-1,prices[a]),) for w in ws} for a in ch.actions}
                best=min(ch.actions,key=prices.get);self.best_late[h]=best
                rootvalue+=Q*len(ws)/64*prices[best]
                n.children[act][o]=(Q*len(ws)/64,ch)
            self.root_prices[act]=rootvalue

@lru_cache(None)
def pl(cell):
    env=TowerModel(cell);return env,Online(env)

def bills(row,issued,order,w):
    resp=reply(row['receipts'],order)
    return row['seconds']+120*(not row['service'] or (issued and resp!=physical_answer(w,order)))

@lru_cache(None)
def test(cell):
    paths=sorted((T/'test_raw').glob('layout_*.json'));assert len(paths)==320
    d,priority=CELLS[cell];order=ORDERS[priority]
    e=0.;base=0.;groups=defaultdict(lambda:[0.,0.,0]);fixed=0.
    for f in paths:
        doc=read(f);w=doc['config']['world'];raw=doc['rows']
        early,passed,returned=(raw[d+'_'+a] for a in ('early','pass','return'))
        e+=(1-Q)*bills(early,False,order,w)+Q*bills(early,True,order,w)
        base+=(1-Q)*bills(passed,False,order,w)
        reached=next(ev for ev in passed['events'] if ev['event']=='dispatch')['ok']
        if not reached or reply(passed['receipts'],order) is not None:
            fixed+=Q*bills(passed,True,order,w);continue
        fields=observations(passed['receipts'])
        ix=[j for f in floors(d) for j in (2*(f-1),2*(f-1)+1)]
        actual=[fields[j] for j in ix]
        # Missing receipts are public; retain their complete pattern for the evaluation oracle.
        obs=sum(y*(2**i) for i,y in enumerate(actual)) if min(actual)>=0 else str(tuple(actual))
        group=groups[obs];group[0]+=Q*bills(passed,True,order,w);group[1]+=Q*bills(returned,True,order,w);group[2]+=1
    return e/320,(base+fixed)/320,{o:[v[0]/320,v[1]/320,v[2]] for o,v in groups.items()}

def measured(cell,root,late):
    e,b,groups=test(cell)
    if root=='A':return e
    return b+sum(v[1 if late.get(o,'B')=='B' else 0] for o,v in groups.items())

def ref(cell):
    d,priority=CELLS[cell];env,_=pl(cell);e,b,groups=test(cell)
    exact=min(env.root_prices,key=env.root_prices.get)
    semantic='A' if origin(d)==ORDERS[priority][0] else 'D'
    late={h[0][1]:a for h,a in env.best_late.items() if h[0][0]=='D'}
    post=b+sum(min(v[:2]) for v in groups.values())
    return dict(direction=d,priority=priority,model_q=env.root_prices,exact_root=exact,rule_root=semantic,
                heldout_q={'A':e,'D':post},test_optimal=min(e,post),
                exact_loss=measured(cell,exact,late),rule_loss=measured(cell,semantic,{}),
                requested_unresolved_by_paid_transcript={str(o):v[2] for o,v in groups.items()})

def one(job):
    cell,budget,i=job;seed=1343200001+i
    c=read(MAIN/'tuning.json')['chosen'];env,solver=pl(cell)
    root,t=solver.action(env.root,budget,c,stream(seed,cell,budget,()))
    late={};times=[]
    for h,ch in env.nodes.items():
        if not h or h[0][0]!=root:continue
        if len(ch.actions)==1:action=ch.actions[0]
        else:
            action,s=solver.action(ch,budget,c,stream(seed,cell,budget,h));times.append(s)
        late[h[0][1]]=action
    base=ref(cell);loss=measured(cell,root,late)
    return dict(cell=cell,budget=budget,seed=seed,action=root,late=late,
                model_root_regret=env.root_prices[root]-min(env.root_prices.values()),correct_relative_exact=root==base['exact_root'],
                test_loss=loss,delta_exact=loss-base['exact_loss'],delta_rule=loss-base['rule_loss'],
                test_regret=loss-base['test_optimal'],searched_destination_histories=len(times),root_cpu=t[0],root_wall=t[1])

def score(workers):
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(one,product(range(4),BUDGETS,range(24)),chunksize=2))
    refs={i:ref(i) for i in range(4)};groups=[];times=[];rng=np.random.default_rng(1343300001);indices=rng.integers(0,24,(10000,24))
    for cell,b in product(range(4),BUDGETS):
        rr=[x for x in rows if x['cell']==cell and x['budget']==b]
        entry=dict(cell=cell,budget=b,correct=sum(r['correct_relative_exact'] for r in rr),n=len(rr))
        for name in ('model_root_regret','delta_exact','delta_rule','test_regret','searched_destination_histories'):
            v=np.array([r[name] for r in rr]);entry[name]=dict(mean=float(v.mean()),seed_95=list(np.quantile(v[indices].mean(axis=1),[.025,.975])))
        groups.append(entry);times.append(dict(cell=cell,budget=b,cpu=np.median([r['root_cpu'] for r in rr]),wall=np.median([r['root_wall'] for r in rr])))
    for r in rows:r.pop('root_cpu');r.pop('root_wall')
    save('policies.json',rows);save('results.json',dict(references=refs,groups=groups));save('timings.json',times)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','score']);p.add_argument('--workers',type=int,default=16);args=p.parse_args()
    fit() if args.stage=='fit' else score(args.workers)
