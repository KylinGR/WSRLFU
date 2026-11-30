"""Supplemental complete three-variable truth-table check of source identity and conflict handling."""
from collections import Counter
from itertools import product,combinations
import argparse,json
from pathlib import Path
from solver import Task
from verify import verify

def dnf(table):
    return ["or",*(["and",*[(["v",i+1] if world&(1<<i) else ["not",["v",i+1]]) for i in range(3)]]
                   for world in range(8) if table&(1<<world))]
def direct(table,c,wanted):
    candidates={i:(v,s) for i,v,s in c["receipts"] if not any(x==v and y!=s for _,x,y in c["receipts"])}
    groups=[set(g)&candidates.keys() for g in c["groups"]]
    if any(not g for g in groups):return "unavailable_source",None
    def worlds(s):
        return [w for w in range(8) if all(any(bool(w&(1<<(abs(l)-1)))==(l>0) for l in cl) for cl in c["domain"])
                and all(bool(w&(1<<(candidates[i][0]-1)))==bool(candidates[i][1]) for i in s)]
    full=worlds(candidates)
    if not full:return "inconsistent",None
    possible={bool(table&(1<<w)) for w in full}
    if len(possible)>1:return "unknown",None
    if wanted not in possible:return "opposite",None
    for k in range(len(candidates)+1):
        for subset in combinations(candidates,k):
            if all(set(subset)&g for g in groups) and all(bool(table&(1<<w))==wanted for w in worlds(subset)):
                return "ready",k
    raise RuntimeError("bad catalog")
def run():
    modes=[
        ([[0,1,1],[1,1,1],[2,2,0],[3,3,1]],[[1,2],[0,3]],[]),
        ([[0,1,1],[1,1,0],[2,2,0]],[[0,2]],[[-3,1]]),
        ([[0,1,1],[1,1,0],[2,2,0]],[[0,1]],[]),
        ([[0,1,1],[1,2,0]],[],[[-1,2]])]
    counts=Counter()
    for table in range(256):
        expr=dnf(table)
        for rec,groups,domain in modes:
            for wanted in (False,True):
                p=dict(n=3,expr=expr,wanted=int(wanted),receipts=rec,groups=groups,domain=domain)
                status,opt=direct(table,p,wanted);task=Task(p);assert task.status()==status
                counts[status]+=1
                if status=="ready":
                    r=task.ihs(lambda msg:None)
                    assert verify(p,r) and r["lower"]==len(r["proof"])==opt
                    assert len(task.optux())==len(task.bdd()[0])==len(task.brute())==opt
                    counts["all_four_optima_verified"]+=1
                task.opp.delete()
    return counts
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);a=p.parse_args();c=run()
    with a.out.open("x") as f:json.dump(dict(c),f,indent=2,sort_keys=True);f.write("\n")
    print(dict(c))
