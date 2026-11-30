"""Budgeted information gathering from empirical Habitat scenario trees."""
from itertools import product
from functools import lru_cache
import numpy as np

ACTIONS=('L','F','R')
NODES=tuple(''.join(x) for length in range(4) for x in product(ACTIONS,repeat=length))
INDEX={x:i for i,x in enumerate(NODES)}
PAIRS=(('chair','sofa'),('chair','plant'),('chair','tv'))
MODES=('separate','joint')
READ=.035
METRE=.05

def pack(symbol,pair):return symbol[pair[0]]*10+symbol[pair[1]]
def tier(s):return 0 if s<4 else 1 if s<7 else 2

def calibrate(trees):
    out={}
    for c in sorted({c for p in PAIRS for c in p}):
        bins=[[0,0],[0,0]]
        for tree in trees:
            # Repeated identical exposures in one layout contribute one calibration case.
            seen=set()
            for row in tree['paths'].values():
                if row['segmentation'] is None:continue
                h=row['pixels'];t=tier(row['symbol'][c])
                if t and h not in seen:
                    bins[t-1][0]+=int(row['localized'][c])
                    bins[t-1][1]+=1;seen.add(h)
        estimates=[(yes+1)/(n+2) for yes,n in bins]
        if estimates[0]>estimates[1]:
            pooled=(sum(x[0] for x in bins)+1)/(sum(x[1] for x in bins)+2)
            estimates=[pooled,pooled]
        out[c]={'counts':bins,'rate':[0.,*estimates]}
    return out

def symbol_distance(left,right):
    def d(x,y):
        tx,ty=tier(x),tier(y)
        if x==y:return 0
        if x==0 or y==0:return 1 if max(x,y)<4 else 4
        return 2*abs(tx-ty)+int((x-1)%3!=(y-1)%3)
    return d(left//10,right//10)+d(left%10,right%10)

class Empirical:
    def __init__(self,trees,fit,pair):
        self.pair=pair; self.fit=fit
        self.obs=np.array([[pack(t['paths'][p]['symbol'],pair) for p in NODES] for t in trees],dtype=np.uint8)
        self.cost=np.array([[READ+METRE*t['paths'][p]['travel'] for p in NODES] for t in trees])
        self.dist=np.array([[symbol_distance(a,b) for b in range(100)] for a in range(100)])
        self.fixed={}
    @lru_cache(maxsize=32768)
    def add(self,state,o):
        a,b=tier(o//10),tier(o%10)
        return max(state[0],a),max(state[1],b),state[2]|(1<<(a*3+b)) if a*b else state[2]
    @lru_cache(maxsize=32768)
    def terminal(self,state,mode):
        if mode=='blind':return (self.terminal(state,'separate')+self.terminal(state,'joint'))/2
        aa,bb=(self.fit[c]['rate'] for c in self.pair)
        if mode=='separate':
            success=aa[state[0]]*bb[state[1]]
        else:
            success=max((aa[i]*bb[j] for i in (1,2) for j in (1,2) if state[2] & (1<<(3*i+j))),default=0.)
        return max(0.,2*success-1)
    def belief(self,path,history):
        loss=np.zeros(len(self.obs))
        for i,o in enumerate(history):
            loss+=self.dist[self.obs[:,INDEX[path[:i]]],o]
        w=np.exp(-.9*(loss-loss.min()))
        return w/w.sum()
    def action(self,path,history,mode,policy):
        state=(0,0,0)
        for o in history:state=self.add(state,o)
        rest=3-len(path)
        if rest==0:return 'stop'
        planmode='blind' if policy=='blind' else mode
        if policy=='stay':return 'stop'
        if policy=='greedy':rest=min(1,rest)
        weights=self.belief(path,history)
        ids=np.arange(len(weights))
        if policy=='shared_first' and not path:
            stops={m:self.terminal(state,m) for m in MODES}
            q={a:{m:self.forced(path,state,ids,weights,rest,m,None,a) for m in MODES} for a in ACTIONS}
            common=max(ACTIONS,key=lambda a:sum(max(stops[m],q[a][m]) for m in MODES))
            return common if q[common][mode]>stops[mode]+1e-10 else 'stop'
        route=self.fixed[mode][0] if policy=='fixed' else None
        return self.choose(path,state,ids,weights,rest,planmode,route)[1]
    def choose(self,path,state,ids,w,rest,mode,route=None):
        value=self.terminal(state,mode);act='stop'
        if rest==0 or (route is not None and len(path)>=len(route)):return value,act
        for a in (ACTIONS if route is None else (route[len(path)],)):
            q=self.forced(path,state,ids,w,rest,mode,route,a)
            if q>value+1e-10:value,act=q,a
        return value,act
    def forced(self,path,state,ids,w,rest,mode,route,a):
        node=INDEX[path+a];seen=self.obs[ids,node]
        q=-float(w@self.cost[ids,node])
        for symbol in np.unique(seen):
            keep=seen==symbol;ww=w[keep];mass=float(ww.sum())
            val,_=self.choose(path+a,self.add(state,int(symbol)),ids[keep],ww/mass,rest-1,mode,route)
            q+=mass*val
        return q
    def fit_fixed(self):
        for mode in MODES:
            best=None
            for plan in NODES:
                value=0.
                for raw in np.unique(self.obs[:,0]):
                    ids=np.flatnonzero(self.obs[:,0]==raw)
                    state=self.add((0,0,0),int(raw))
                    weights=np.full(len(ids),1/len(ids))
                    v,_=self.choose('',state,ids,weights,len(plan),mode,plan)
                    value+=len(ids)/len(self.obs)*v
                if best is None or value>best[1]+1e-10:best=(plan,value)
            self.fixed[mode]=best
    def proof(self,rows,mode):
        # Only caller-visible accepted boxes and confidence bins choose the cited frames.
        a,b=self.pair
        best=(0.,None)
        for i,first in enumerate(rows):
            ta=tier(first['symbol'][a]);pa=self.fit[a]['rate'][ta]
            for j,second in enumerate(rows):
                if i!=j and mode=='joint':continue
                tb=tier(second['symbol'][b]);pb=self.fit[b]['rate'][tb]
                if pa*pb>best[0]:best=(pa*pb,(i,j))
        return best[1] if best[0]>.5 else None
