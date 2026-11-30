"""Separate grounded-sufficiency, counterworld and cardinality-bound verifier."""
from pysat.card import CardEnc
from pysat.solvers import Solver

def polarity(e,w):
    t,*args=e
    if t=="v":return bool(w>>(args[0]-1)&1)
    if t=="not":return not polarity(args[0],w)
    if t=="k":return sum(polarity(x,w) for x in args[1:])>=args[0]
    return (all if t=="and" else any)(polarity(child,w) for child in args)
def signed(w,s):
    return bool(w>>(abs(s)-1)&1)==(s>0)
def input_rec(p):
    admissible={}
    for rid,x,v in p["receipts"]:
        if all(other_v==v for _,other_x,other_v in p["receipts"] if other_x==x):
            admissible[rid]=x if v else -x
    return admissible
def alternative(p):
    """Output encodings use native cardinality bounds, unlike the studied circuits."""
    cs=list(p["domain"]);top=[p["n"]]
    def build(e):
        typ,*args=e
        if typ=="v":return args[0]
        if typ=="not":return -build(args[0])
        k=args.pop(0) if typ=="k" else (len(args) if typ=="and" else 1)
        xs=[build(z) for z in args]
        top[0]+=1;v=top[0]
        if k<=0:cs.append([v]);return v
        if k>len(xs):cs.append([-v]);return v
        for guard,card,lim in ((-v,CardEnc.atleast,k),(v,CardEnc.atmost,k-1)):
            form=card(xs,bound=lim,top_id=top[0]);top[0]=max(top[0],form.nv)
            cs.extend([guard,*clause] for clause in form.clauses)
        return v
    val=build(p["expr"])
    return cs,(val if p["wanted"] else -val)
def verify(p,record):
    receipts=input_rec(p)
    groups=[set(g)&receipts.keys() for g in p["groups"]]
    cs,target=alternative(p);allpaid=list(receipts.values())
    with Solver(name="m22",bootstrap_with=cs) as other:
        if any(not g for g in groups): expected="unavailable_source"
        elif not other.solve(assumptions=allpaid):expected="inconsistent"
        elif other.solve(assumptions=[-target,*allpaid]):
            expected="unknown" if other.solve(assumptions=[target,*allpaid]) else "opposite"
        else:expected="ready"
        if expected!="ready":
            assert record["status"]==expected,(record,expected)
            return True
        if record["proof"] is None:return False
        proof=set(record["proof"])
        assert len(proof)==len(record["proof"]) and proof<=receipts.keys() and all(proof&g for g in groups)
        assert not other.solve(assumptions=[-target,*[receipts[j] for j in proof]])
    cuts=list(groups)
    for w in record.get("worlds",[]):
        assert 0<=w<1<<p["n"]
        assert all(any(signed(w,x) for x in c) for c in p["domain"])
        assert polarity(p["expr"],w)!=bool(p["wanted"])
        edge={j for j,sgn in receipts.items() if not signed(w,sgn)}
        assert edge and edge&proof
        cuts.append(edge)
    lb=record.get("lower",0)
    if lb:
        ids={j:i for i,j in enumerate(receipts,1)}
        card=CardEnc.atmost(list(ids.values()),lb-1)
        clauses=[[ids[j] for j in c] for c in cuts]+card.clauses
        with Solver(name="m22",bootstrap_with=clauses) as second:
            assert not second.solve()
    assert 0<=lb<=len(proof)
    return True
