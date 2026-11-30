"""Independent truth-table and Kleene-cube audit of all minimal certificates and route outcomes."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
from compiler import Diagram,menus

HERE=Path(__file__).resolve().parent
NAMES=("sighting","missing","endpoints")


@lru_cache(None)
def cylinders(n):
    return [[sum(1<<w for w in range(1<<n) if (w>>v)&1==value)
             for value in (0,1)] for v in range(n)]


def truth_mask(family):
    table=0
    for w in range(8):
        bits=[w>>i&1 for i in range(3)]
        val=any(bits) if family=="sighting" else not all(bits) if family=="missing" else bits[0] or bits[2]
        if val:table|=1<<w
    return table


def surviving(obs, chosen):
    possible=(1<<(1<<len(obs)))-1
    atoms=cylinders(len(obs))
    for i,s in enumerate(obs):
        if chosen & (1<<i):possible &= atoms[i][s]
    return possible


def cubes(obs, certifies):
    known=sum(1<<i for i,a in enumerate(obs) if a>=0)
    sub=known
    sufficient=set()
    while True:
        if certifies(sub):sufficient.add(sub)
        if not sub:break
        sub=(sub-1)&known
    # An upward-closed family is minimal exactly when no single observation can be removed.
    return frozenset(s for s in sufficient if not any(s^(1<<i) in sufficient for i in range(len(obs)) if s&(1<<i)))


def semantic_cubes(table,obs,wanted):
    target=table if wanted else ~table
    return cubes(obs,lambda m:surviving(obs,m)&~target==0)


def strong_kleene(expression,obs):
    code,*args=expression
    if code=="site":return obs[args[0]]
    vals=[strong_kleene(piece,obs) for piece in args]
    if code=="not":return -1 if vals[0]<0 else 1-vals[0]
    if code=="and":return 0 if 0 in vals else -1 if -1 in vals else 1
    if code=="or":return 1 if 1 in vals else -1 if -1 in vals else 0
    raise ValueError(code)


def syntax_cubes(expr,obs,wanted):
    return cubes(obs,lambda m:strong_kleene(expr,[v if m&(1<<i) else -1 for i,v in enumerate(obs)])==wanted)


def source_witness(cube,n):
    return tuple(i for i in range(n) if cube&(1<<i))


def diagram_from_table(d,table,n):
    def shannon(site,world):
        if site==n:return (table>>world)&1
        return d.make(site,shannon(site+1,world),shannon(site+1,world|(1<<site)))
    return shannon(0,0)


def independent_properties():
    res={}
    rng=random.Random(19171107)
    for n,tables in [(3,range(256)),(4,[rng.getrandbits(16) for _ in range(32)]),
                     (5,[rng.getrandbits(32) for _ in range(12)])]:
        count=0;examples_multi=0
        for table in tables:
            d=Diagram();node=diagram_from_table(d,table,n)
            for o in product((-1,0,1),repeat=n):
                for v in (0,1):
                    truth=semantic_cubes(table,o,v);calc=d.cert(node,o,v)
                    assert truth==calc
                    examples_multi+=int(len(truth)>1);count+=1
        res[str(n)]={"truth_tables":len(tables),"answer_family_checks":count,"families_with_multiple_minimal_proofs":examples_multi}
    return res


def study(p):
    original=menus();computed={}
    proof_checks=0
    for family,pair in original.items():
        ground=truth_mask(family)
        diagram=Diagram()
        canonical=diagram_from_table(diagram,ground,3)
        for idx,expr in enumerate(pair):
            assert diagram.compile(expr)==canonical
            for obs in product((-1,0,1),repeat=3):
                for name in ("compiled","syntax","completion"):
                    witness=(None,())
                    for v in (0,1):
                        semantic=semantic_cubes(ground,obs,v)
                        assert diagram.cert(canonical,obs,v)==semantic
                        data_cubes=syntax_cubes(expr,obs,v) if name=="syntax" else semantic
                        assert all(any(s&c==s for s in semantic) for c in data_cubes)
                        if data_cubes:
                            opts=[source_witness(m,3) for m in data_cubes]
                            assert witness[0] is None
                            witness=(v,min(opts,key=lambda s:(len(s),s)))
                        if name=="compiled":proof_checks+=1
                    computed[family,idx,name,obs]=witness
    assert proof_checks==324
    take=Counter();changed=Counter();counts={}
    for r in [json.loads(j) for j in p.read_text().splitlines()]:
        state=r["channels"]["context"]
        for c in range(3):
            obs=tuple(s[c] if g[c]>=950 else -1 for s,g in zip(state["sign"],state["grade"]))
            gold=tuple(f[c] for f in r["gold"])
            for family in NAMES:
                table=truth_mask(family)
                valid_worlds=surviving(gold,sum(1<<i for i,g in enumerate(gold) if g>=0))
                records={}
                for i,name in product((0,1),("syntax","compiled","completion")):
                    key=(family,i,name)
                    initial=obs[:2]+(-1,)
                    would_buy=computed[key+(initial,)][0] is None and any(
                        computed[key+(obs[:2]+(s,),)][0] is not None for s in (0,1))
                    val,w=computed[key+(obs if would_buy else initial,)]
                    records[i,name]=(2+would_buy,val,w)
                    ct=counts.setdefault("/".join(map(str,key)),Counter())
                    ct["jobs"]+=1;ct["reads"]+=2+would_buy;ct["paid_third"]+=int(would_buy)
                    if val is None:ct["unknown"]+=1;continue
                    truth_ok=(valid_worlds & (~table if val else table))==0
                    source_ok=all(gold[t]==obs[t] and (not obs[t] or r["iou"][t][c]>=.5) for t in w)
                    ct["supported" if truth_ok and source_ok else "unsupported"]+=1
                assert records[0,"compiled"]==records[1,"compiled"]==records[0,"completion"]==records[1,"completion"]
                initial,expanded=records[0,"syntax"],records[1,"syntax"]
                changed[family+"/pairs"]+=1
                changed[family+"/syntax_different_route"]+=int(initial[0]!=expanded[0])
                changed[family+"/syntax_different_answer"]+=int(initial[1]!=expanded[1])
                take[family+"/syntax_expanded_reads_more"]+=int(expanded[0]>initial[0])
                take[family+"/syntax_expanded_reads_less"]+=int(expanded[0]<initial[0])
    return {"paired":changed,"results":counts,"syntax_direction":take}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_file",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    a=parser.parse_args()
    lock=json.loads((HERE/"lock.json").read_text())
    for path,h in lock["files"].items():assert sha256((HERE/path).read_bytes()).hexdigest()==h
    out=study(a.test_file)
    expected=json.loads((HERE/"results.json").read_bytes())
    assert out["paired"]==expected["paired"] and out["results"]==expected["results"]
    out["registered_jobs"]=sum(v for k,v in out["paired"].items() if k.endswith("/pairs"))
    out["independent_truth_tables"]=independent_properties()
    with a.output.open("x") as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
