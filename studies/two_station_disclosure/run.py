"""Corner game with state-dependent requests for a second real, dated observation."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

P=Path(__file__).resolve().parent
DATA=P.parent/'registered_ray_patrol'/'measurements.json'
TRAIN={'office1-2','corridor1-2','home1-2'}
CORNERS=tuple(product((0.,.5),repeat=2))
SHIFTS=CORNERS+((.25,.25),(.1,.4),(.4,.1))
OBS=(-1,0,1,2)  # 2 is an externally erased packet
R='root'
def read_rows(training):
    population=[r for r in json.loads(DATA.read_bytes()) if (r['visit'] in TRAIN)==training]
    return population,[r for r in population if r['menu']]
def key(tag,obs):
    return tag+'/'+str(obs)
def write(name,d):
    (P/name).write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')

class Tree:
    def __init__(self,rows,rates,fee,timecost,single=False):
        self.fee=fee;self.timecost=timecost;self.single=single
        n=len(rows);masks=np.array(list(product((0,1),repeat=2)),bool)
        native=np.array([[s['paid'][0] for s in r['menu']] for r in rows])
        self.obs=np.where(masks[None,:,:],2,native[:,None,:]).reshape(-1,2)
        self.ref=np.repeat([r['current'][0] for r in rows],4)
        self.gap=np.repeat([r['separation_s'] for r in rows],4)
        prob=np.array([np.prod(np.where(masks,np.array(v),1-np.array(v)),axis=1) for v in rates]).T
        self.w=np.tile(prob,(n,1))/n
        self.zeros=np.zeros(len(rates));self.nodes={}
        self.expand(R,np.ones(4*n,bool),(),None)
    def expand(self,h,mask,obs,when):
        options={}; self.nodes[h]=options
        def scalar(x):
            return np.asarray(x)@self.w[mask] if not np.isscalar(x) else x*self.w[mask].sum(axis=0)
        for claim in [0]+sorted({s for s in obs if s in (-1,1)}):
            truth=self.ref[mask]
            loss=np.ones(len(truth)) if not claim else np.where(truth==0,1,2*(truth!=claim))
            options[str(claim)]=(scalar(loss),())
        requests=('E','L') if h==R else ('L',) if when=='E' and not self.single else ()
        for a in requests:
            children=[]
            for s in OBS:
                child=key(h+'/'+a,s);children.append(child)
                self.expand(child,mask&(self.obs[:,int(a=='L')]==s),obs+(s,),a)
            options[a]=(scalar(self.fee+(self.timecost*self.gap[mask] if a=='L' else 0)),children)
    def plan(self,q):
        table={}
        def go(h):
            opts={a:cost+sum((go(ch) for ch in children),start=self.zeros.copy()) for a,(cost,children) in self.nodes[h].items()}
            a=min(opts,key=lambda a:round(float(opts[a]@q),11));table[h]=a
            return opts[a]
        cost=go(R);return table,cost
    def evaluate(self,tab):
        def go(h):
            cost,children=self.nodes[h][tab[h]]
            return cost+sum((go(ch) for ch in children),start=self.zeros.copy())
        return go(R)
    def seq(self,oracle):
        names=[(h,a) for h,opts in self.nodes.items() for a in opts];ix={v:i for i,v in enumerate(names)};n=len(names)
        eq=[];rhs=[];parent={}
        for h,a in names:
            for child in self.nodes[h][a][1]:parent[child]=ix[h,a]
        for h,opts in self.nodes.items():
            v=np.zeros(n+1)
            for a in opts:v[ix[h,a]]=1
            if h!=R:v[parent[h]]-=1
            eq.append(v);rhs.append(float(h==R))
        C=np.array([self.nodes[h][a][0] for h,a in names]).T
        res=linprog([0]*n+[1],A_ub=np.c_[C,-np.ones(len(oracle))],b_ub=oracle,
                    A_eq=csr_matrix(eq),b_eq=rhs,bounds=[(0,1)]*n+[(None,None)],method='highs')
        assert res.success
        return float(res.fun)
    def behavior(self,tab):
        n=self.obs.shape[0];out=Counter()
        vectors={k:np.zeros(n) for k in ['reads','second_read','delay','correct','wrong','unverified','open','recovered','paid_late']}
        for i,(e,l) in enumerate(self.obs):
            h=R;a=tab[h];reads=0;late=False
            while a in ('E','L'):
                reads+=1;late|=a=='L';h=key(h+'/'+a,e if a=='E' else l);a=tab[h]
            val=int(a);truth=self.ref[i]
            category='open' if val==0 else 'unverified' if truth==0 else 'correct' if val==truth else 'wrong'
            for k,v in [('reads',reads),('second_read',reads==2),('paid_late',late),('delay',self.gap[i] if late else 0),
                        (category,1),('recovered',reads==2 and e in (0,2) and val==truth and bool(val))]:
                vectors[k][i]=v
        return {k:v@self.w for k,v in vectors.items()}

def game(tree,oracle):
    tables=[];costs=[];seen={}
    def insert(q):
        t,c=tree.plan(q);pid=json.dumps(t,sort_keys=True)
        if pid not in seen:
            seen[pid]=len(tables);tables.append(t);costs.append(c)
        return c
    for q in np.eye(4):insert(q)
    for _ in range(500):
        r=np.array(costs)-oracle;n=len(costs)
        p=linprog([0]*n+[1],A_ub=np.c_[r.T,-np.ones(4)],b_ub=np.zeros(4),A_eq=[[1]*n+[0]],b_eq=[1],bounds=[(0,1)]*n+[(None,None)],method='highs')
        assert p.success
        q=-p.ineqlin.marginals
        c=insert(q);upper=p.fun;lower=float((c-oracle)@q)
        if upper-lower<1e-8:
            mixture=[{'p':float(prob),'policy':tab} for prob,tab in zip(p.x[:n],tables) if prob>1e-10]
            assert abs(tree.seq(oracle)-upper)<1e-8
            return {'value':float(upper),'gap':upper-lower,'adversary':q.tolist(),'mix':mixture,'columns':len(costs)}
        assert n<len(costs)
    raise ValueError('pricing oracle failed to converge')

def fixed(tree,which):
    table={}
    for h,options in tree.nodes.items():
        parts=h.split('/'); ob=[int(s) for s in parts[2::2]]; signs=[s for s in ob if s in (-1,1)]
        if h==R:a={'none':'0','early':'E','late':'L','early_late':'E','both':'E'}[which]
        elif 'L' in options and (which=='both' or (which=='early_late' and not signs)):a='L'
        else:a=str(signs[0] if signs else 0)
        table[h]=a
    return table
def crossweights(x,y):
    return np.array([(2*x if a else 1-2*x)*(2*y if b else 1-2*y) for a,b in CORNERS])
def training():
    _,rows=read_rows(True);assert len(rows)==102
    design={}
    for fee,lam in product((.05,.25,.50),(0,.01)):
        t=Tree(rows,CORNERS,fee,lam)
        oracle=np.array([t.plan(q)[1][j] for j,q in enumerate(np.eye(4))])
        full=game(t,oracle);single=game(Tree(rows,CORNERS,fee,lam,True),oracle)
        controls={'minimax':full['mix'],'one_station':single['mix']}
        for x in SHIFTS:controls[str(x)]=[{'p':1.,'policy':t.plan(crossweights(*x))[0]}]
        for a in ('none','early','late','early_late','both'):controls[a]=[{'p':1.,'policy':fixed(t,a)}]
        qlist={'correlated':np.array([.5,0,0,.5]),'opposed':np.array([0,.5,.5,0]),'independent':np.ones(4)/4}
        association={s:{'optimal':float(t.plan(q)[1]@q),'first':t.plan(q)[0][R],'midpoint_cost':float(t.plan(qlist['independent'])[1]@q)} for s,q in qlist.items()}
        design[str((fee,lam))]={'full':full,'one':single,'controls':controls,'fit_oracle':oracle.tolist(),'association':association}
    write('frozen.json',design);(P/'fit.sha256').write_text(sha256((P/'frozen.json').read_bytes()).hexdigest()+'  frozen.json\n')

def testing():
    manifest=(P/'fit.sha256').read_text().split()[0];assert sha256((P/'frozen.json').read_bytes()).hexdigest()==manifest
    population,rows=read_rows(False);assert len(rows)==479 and len(population)==1050
    design=json.loads((P/'frozen.json').read_bytes());out={}
    visits=sorted({r['visit'] for r in population})
    for fee,lam in product((.05,.25,.50),(0,.01)):
        k=str((fee,lam));d=design[k];per={}
        for v,rr in [('all',rows)]+[(v,[r for r in rows if r['visit']==v]) for v in visits]:
            if not rr:per[v]={'n':0};continue
            t=Tree(rr,SHIFTS,fee,lam);stats={}
            for name,mix in d['controls'].items():
                metrics=Counter()
                for cp in mix:
                    tab=cp['policy']; prob=cp['p']
                    metrics['loss']+=prob*t.evaluate(tab)
                    for tag,arr in t.behavior(tab).items():metrics[tag]+=prob*arr
                assert np.max(np.abs(metrics['loss']-(fee*metrics['reads']+metrics['open']+metrics['unverified']+2*metrics['wrong']+lam*metrics['delay'])))<1e-9
                stats[name]={s:y.tolist() for s,y in metrics.items()}
            per[v]={'n':len(rr),'policies':stats}
        out[k]=per
    counts=Counter((r['menu'][0]['paid'][0],r['menu'][1]['paid'][0],r['current'][0]) for r in rows)
    write('results.json',{'training_hash':manifest,'shifts':SHIFTS,'test_jobs':len(population),'legal':len(rows),'visit_counts':dict(Counter(r['visit'] for r in rows)),'physical_sign_pairs':{str(k):v for k,v in sorted(counts.items())},'results':out})

if __name__=='__main__':
    if sys.argv[1]=='fit':training()
    elif sys.argv[1]=='test':testing()
    else:raise ValueError('choose fit or test')
