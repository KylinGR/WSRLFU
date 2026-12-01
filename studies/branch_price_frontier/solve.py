"""Exact early verification of dated instrumentation records before an assignment is known."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
from time import perf_counter
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
SEED=652911

@dataclass(frozen=True)
class Site:
    mass:float
    prob_one:float
    flip:float
    motion:tuple
    omission:float
    early_fee:float
    slots:int
    late_fee:float
    late_survival:float
    late_allowed:bool


def inspection(site,bit):
    # Historical bit identifies a better placement; today's actual instrument can flip.
    result=[]
    for pos,cost in enumerate(site.motion):
        chance=1-site.flip if pos==bit else site.flip
        result.append(cost+site.omission*(1-chance))
    return np.array([*result,site.omission])


def local_values(site):
    local=np.array([inspection(site,0),inspection(site,1)])
    dist=np.array([1-site.prob_one,site.prob_one])
    acquired=dist@local.min(axis=1)
    without_read=(dist@local).min()
    if site.late_allowed:
        late=site.late_fee+site.late_survival*acquired+(1-site.late_survival)*site.omission
        without_read=min(without_read,late)
    return float(without_read),float(acquired)


def factorized(sites,capacity):
    base=0.; options=[]
    for j,s in enumerate(sites):
        h,a=local_values(s)
        base+=s.mass*h
        options.append(s.mass*(h-a)-s.early_fee)
    # The selected set is reconstructed by parent pointers from each stage.
    value=np.zeros(capacity+1)
    choices=[]
    for s,g in zip(sites,options):
        pick=np.zeros(capacity+1,dtype=bool)
        if s.slots<=capacity:
            candidate=value[:-s.slots]+g
            pick[s.slots:]=candidate>value[s.slots:]+1e-12
            value[s.slots:]=np.maximum(value[s.slots:],candidate)
        choices.append(pick)
    chosen=[]
    space=capacity
    for j in reversed(range(len(sites))):
        if choices[j][space]:
            chosen.append(j)
            space-=sites[j].slots
    return float(base-value[-1]),sorted(chosen),options,base


def generic(sites,capacity):
    # A complete early history stores known bits. Depart mixes over actual assignment,
    # models persistent instrument states and delayed report availability explicitly.
    # All candidate prefetch actions are evaluated recursively, both replies included.
    n=len(sites)
    states=np.array(list(product((0,1),repeat=n)),dtype=int)
    mass=np.ones(len(states))
    risk=[]
    for j,s in enumerate(sites):
        mass*=np.where(states[:,j],s.prob_one,1-s.prob_one)
        risk.append(np.stack([inspection(s,0),inspection(s,1)])[states[:,j]])
    @lru_cache(None)
    def evaluate(history):
        active=np.ones(len(mass),dtype=bool)
        for j,known in enumerate(history):
            if known>=0:active&=states[:,j]==known
        posterior=mass[active]
        posterior=posterior/posterior.sum()
        available=capacity-sum(s.slots for s,y in zip(sites,history) if y>=0)
        stop=0.
        for j,s in enumerate(sites):
            physical=risk[j][active]
            best=(posterior@physical).min()
            if history[j]<0 and s.late_allowed:
                after=0.
                for bit in (0,1):
                    branch=states[active,j]==bit
                    after+=(posterior[branch]@physical[branch]).min()
                option=s.late_fee+s.late_survival*after+(1-s.late_survival)*s.omission
                best=min(best,option)
            stop+=s.mass*best
        best=stop
        for j,s in enumerate(sites):
            if history[j]>=0 or s.slots>available:continue
            cost=s.early_fee
            for bit in (0,1):
                prob=posterior[states[active,j]==bit].sum()
                nxt=history[:j]+(bit,)+history[j+1:]
                cost+=prob*evaluate(nxt)
            best=min(best,cost)
        return best
    opt=evaluate((-1,)*n)
    return float(opt),evaluate.cache_info().currsize


def instance(rng,k):
    mass=rng.integers(1,13,k).astype(float); mass/=mass.sum()
    return [Site(mass[j],float(rng.choice([.2,.35,.5,.65,.8])),float(rng.choice([0.,.1,.25,.5])),
                 tuple(rng.choice([0.,.5,2.],2)),float(rng.choice([8.,20.,40.])),
                 float(rng.choice([0.,.1,.3,.7,1.5,3.])),int(rng.integers(1,4)),
                 float(rng.choice([0.,.5,2.,4.])),float(rng.choice([0.,.25,.75,1.])),bool(rng.integers(2))) for j in range(k)]


def summary(sites,capacity,independent):
    opt,selected,gain,base=factorized(sites,capacity)
    eager_all=base-sum(gain) if sum(s.slots for s in sites)<=capacity else None
    def greedy(order,positive):
        cap=capacity;value=base
        for j in order:
            if sites[j].slots<=cap and (not positive or gain[j]>1e-12):
                cap-=sites[j].slots;value-=gain[j]
        return float(value)
    best=None;states=None
    if independent:
        best,states=generic(sites,capacity)
        assert abs(best-opt)<1e-9
    return dict(k=len(sites),capacity=capacity,optimum=opt,chosen=selected,full_prefetch=eager_all,
                force_defer=base,optimistic_free_all=sum(s.mass*local_values(s)[1] for s in sites),
                one_step_greedy=greedy(sorted(range(len(sites)),key=lambda j:-gain[j]),True),
                gain_density=greedy(sorted(range(len(sites)),key=lambda j:-gain[j]/sites[j].slots),True),
                eager_feasible=greedy(sorted(range(len(sites)),key=lambda j:-sites[j].mass),False),
                exact_sequential_enumeration=best,belief_states=states)


def main():
    rng=np.random.default_rng(SEED)
    rows=[];t=perf_counter()
    for k in range(1,9):
        for rep in range(6):
            sites=instance(rng,k)
            cap=sum(s.slots for s in sites)
            for budget in sorted({0,cap//2,cap}):
                rows.append(summary(sites,budget,True))
    elapsed=perf_counter()-t
    # Deliberately constructed complementary example: myopic singleton reward vs two
    # affordable smaller measures. Other worlds above were fixed-seed all-comer draws.
    settings=[Site(p,.5,0,(0,0),om,fee,slots,0,0,False) for p,om,fee,slots in
              [(.4,20,1,2),(.3,20,1,1),(.3,20,1,1)]]
    witness=summary(settings,2,True)
    assert witness['chosen']==[1,2] and witness['one_step_greedy']>witness['optimum']
    large=instance(rng,1024)
    begin=perf_counter();large_row=summary(large,512,False);large_seconds=perf_counter()-begin
    stats={'experiments':rows,'greedy_counterexample':witness,'large':large_row,
           'large_seconds':large_seconds,'small_seconds':elapsed,'worst_discrepancy':max(abs(x['optimum']-x['exact_sequential_enumeration']) for x in rows)}
    (ROOT/'results.json').write_text(json.dumps(stats,indent=2)+'\n')
    print('small',len(rows),'max error',stats['worst_discrepancy'],'large elapsed',large_seconds)
if __name__=='__main__':
    main()
