"""Lazy first-action certification for acyclic graphs with uncertain source costs."""
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np

TOL = 1.e-9

@dataclass(frozen=True)
class Arc:
    name: str
    fixed: float
    sources: tuple
    after: tuple = ()  # (probability, earlier node id) pairs

class ActionValue(NamedTuple):
    mid: float
    low: float
    high: float
    used: np.ndarray
    use_min: np.ndarray
    use_max: np.ndarray

class NodeValue(NamedTuple):
    chosen: int
    low: float
    high: float
    used: np.ndarray
    use_min: np.ndarray
    use_max: np.ndarray
    actions: tuple

class LazySource:
    """Public prior and class-blind provider envelope; private calibrated cells."""
    def __init__(self, weights, cells, lower, upper):
        self.prior=np.asarray(weights,float)
        self.cells=np.asarray(cells,float)
        self.lower=np.asarray(lower,float).copy()
        self.upper=np.asarray(upper,float).copy()
        if self.cells.shape != (len(lower),len(self.prior)) or self.upper.shape!=self.lower.shape:
            raise ValueError('provider dimensions')
        self.order=np.argsort(-self.prior,kind='stable')
        self.lo0=self.lower.copy();self.hi0=self.upper.copy()
        self.next=np.zeros(len(lower),int)
        self.cells_read=[]
        self.rates={}
        self.orders=[self.order.copy() for _ in lower]

    def interval(self):
        return self.lower.copy(), self.upper.copy()

    def priority_mass(self):
        out=np.zeros_like(self.lower)
        for s,cursor in enumerate(self.next):
            if cursor<len(self.order) and self.upper[s]-self.lower[s]>TOL:
                out[s]=self.prior[self.orders[s][cursor]]/self.prior[self.orders[s][cursor:]].sum()
        return out

    def request(self,s):
        cursor=self.next[s]
        # The planner can request a calibrated class/source mechanism, never
        # the type of the cargo in the actual dispatch.
        c=int(self.orders[s][cursor])
        rate=self.cells[s,c]
        if rate<self.lo0[s]-TOL or rate>self.hi0[s]+TOL:
            raise ValueError('retrieved cell violates the declared envelope')
        self.lower[s]+=self.prior[c]*(rate-self.lo0[s])
        self.upper[s]-=self.prior[c]*(self.hi0[s]-rate)
        self.rates[s,c]=rate
        self.next[s]+=1
        self.cells_read.append((int(s),int(c)))
        if self.next[s]==len(self.prior):
            self.upper[s]=self.lower[s]
        return float(rate)

    def replace_public_prior(self, weights):
        weights=np.asarray(weights,float)
        if weights.shape!=self.prior.shape or np.any(weights<0) or abs(weights.sum()-1)>TOL:
            raise ValueError("incorrect new identity prior")
        self.prior=weights
        self.order=np.argsort(-weights,kind='stable')
        self.lower=self.lo0.copy();self.upper=self.hi0.copy()
        for (s,c),rate in self.rates.items():
            self.lower[s]+=weights[c]*(rate-self.lo0[s])
            self.upper[s]-=weights[c]*(self.hi0[s]-rate)
        for s in range(len(self.lower)):
            self.orders[s]=np.array([c for c in self.order if (s,c) in self.rates]
                                    +[c for c in self.order if (s,c) not in self.rates])


def exact(graph, values, root=None):
    """Factored backward DP, identical graph and source contract for all solvers."""
    root=len(graph)-1 if root is None else root
    best=[];policy=[]
    for arcs in graph[:root+1]:
        q=[a.fixed+np.dot(a.sources,values)+sum(p*best[child] for p,child in a.after) for a in arcs]
        k=int(np.argmin(q));best.append(q[k]);policy.append(k)
    return policy, best[root], np.array(q)


def intervals(graph, lower, upper, root):
    mid=(lower+upper)/2
    cache=[]
    for arcs in graph[:root+1]:
        qs=[]
        for a in arcs:
            sf=np.asarray(a.sources)
            base=a.fixed
            occ=sf.copy();luse=sf.copy();huse=sf.copy()
            lv=base+sf@lower;hv=base+sf@upper;mv=base+sf@mid
            for p,c in a.after:
                item=cache[c]
                lv+=p*item.low;hv+=p*item.high
                mv+=p*item.actions[item.chosen].mid
                occ+=p*item.used;luse+=p*item.use_min;huse+=p*item.use_max
            qs.append(ActionValue(mv,lv,hv,occ,luse,huse))
        chosen=int(np.argmin([q.mid for q in qs]))
        high=min(q.high for q in qs);possible=[q for q in qs if q.low<=high+TOL]
        cache.append(NodeValue(chosen,min(q.low for q in qs),high,qs[chosen].used,
                               np.min([q.use_min for q in possible],axis=0),
                               np.max([q.use_max for q in possible],axis=0),tuple(qs)))
    return cache[root]


def choose(graph, store, mode='paired', root=None):
    """Return the selected root action, certified regret ceiling and search costs."""
    root=len(graph)-1 if root is None else root
    start=len(store.cells_read)
    sweeps=0
    while True:
        lo,hi=store.interval();rng=np.maximum(hi-lo,0)
        n=intervals(graph,lo,hi,root);sweeps+=1
        pick=n.chosen;inc=n.actions[pick]
        j_inc_lo=inc.mid-.5*inc.used@rng
        comparisons=[];impacts=[];absolute_impacts=[]
        for k,alt in enumerate(n.actions):
            if k==pick:
                continue
            ordinary=alt.low-inc.high
            # For any currently possible rival continuation, nonnegative
            # increments above lo cancel on the shared part of source usage.
            paired=alt.low-j_inc_lo-np.maximum(inc.used-alt.use_min,0.)@rng
            # Alternative symmetric bound around the midpoint. Bounds apply
            # only to continuations which could be optimal for a completion.
            extent=np.maximum(abs(alt.use_min-inc.used),abs(alt.use_max-inc.used))
            centered=alt.mid-inc.mid-.5*extent@rng
            score=ordinary if mode.startswith('absolute') else max(ordinary,paired,centered)
            if mode=='recourse' and score < -TOL:
                from recourse import root_gap
                exact_gap=root_gap(graph,root,pick,k,lo,hi)
                if exact_gap is not None:
                    score=max(score,-exact_gap)
            comparisons.append(float(score))
            if score < -TOL:
                impacts.append(extent*rng)
                absolute_impacts.append((inc.used+alt.use_max)*rng)
        bad=max(0.,-min(comparisons,default=0.))
        if bad<=TOL:
            return dict(action=pick,name=graph[root][pick].name,regret_bound=bad,
                        paid=len(store.cells_read)-start,sweeps=sweeps,unresolved=(rng>TOL).tolist(),
                        margins=comparisons)
        imp=absolute_impacts if mode=='absolute' else impacts
        scores=np.max(imp,axis=0)*store.priority_mass()
        if scores.max()<=TOL:
            scores=rng*store.priority_mass()
        if scores.max()<=1.e-15:
            raise RuntimeError('uncertified root with no remaining model precision')
        store.request(int(np.argmax(scores)))


def signed_update(facts, obs, source, acquired):
    """Only a valid acquired terminal receipt populates the cargo field."""
    if acquired and source is not None and obs is not None:
        facts['cargo']=(obs,source)
    return facts
