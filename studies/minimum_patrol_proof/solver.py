"""Countermodel-guided minimum paid-source proof with independently checkable bounds."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import importlib.util
from pysat.card import CardEnc
from pysat.examples.optux import OptUx
from pysat.examples.rc2 import RC2
from pysat.formula import WCNF
from pysat.solvers import Solver

HIST=Path(__file__).resolve().parents[1]/"order_compiler"/"compiler.py"
def historical():
    spec=importlib.util.spec_from_file_location("historical_paid_diagram",HIST)
    lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib)
    return lib
def boolean(expr,w):
    op,*a=expr
    if op=="v":return w[a[0]-1]
    if op=="not":return not boolean(a[0],w)
    if op=="and":return all(boolean(z,w) for z in a)
    if op=="or":return any(boolean(z,w) for z in a)
    if op=="k":return sum(boolean(z,w) for z in a[1:])>=a[0]
    raise ValueError(op)
def freeze(x):return tuple(freeze(v) if isinstance(v,list) else v for v in x)
def compile_expr(expr,op,atom,true,false):
    @lru_cache(None)
    def run(e):
        typ,*a=e
        if typ=="v":return atom(a[0])
        if typ=="not":return op("not",run(a[0]))
        if typ!="k":return op(typ,*(run(x) for x in a))
        threshold=a[0];xs=[run(x) for x in a[1:]]
        # Threshold by dynamic programming with structural sharing; counts are local Boolean gates.
        if threshold<=0:return true
        if threshold>len(xs):return false
        state=[true]+[false]*threshold
        for count,x in enumerate(xs,1):
            for j in range(min(count,threshold),0,-1):
                state[j]=op("or",state[j],op("and",x,state[j-1]))
        return state[threshold]
    return run(freeze(expr))
class CNF:
    def __init__(self,p):
        self.top=p["n"]+1;self.T=self.top;self.cs=[[self.T]]
        def gate(op,*xs):
            if op=="not":return -xs[0]
            select=1 if op=="and" else -1
            if -select*self.T in xs:return -select*self.T
            signed=list(dict.fromkeys(x for x in xs if x!=select*self.T))
            if any(-x in signed for x in signed):return -select*self.T
            if not signed:return select*self.T
            if len(signed)==1:return signed[0]
            self.top+=1;z=select*self.top
            vals=[select*x for x in signed]
            self.cs.extend([[-self.top,x] for x in vals]);self.cs.append([self.top,*[-x for x in vals]])
            return z
        val=compile_expr(p["expr"],gate,lambda x:x,self.T,-self.T)
        self.goal=val if p["wanted"] else -val
        self.cs.extend(p["domain"])

def clean(p):
    signs={}
    for _,x,s in p["receipts"]:signs.setdefault(x,set()).add(s)
    clean={i:x if s else -x for i,x,s in p["receipts"] if len(signs[x])==1}
    groups=[sorted(set(g)&clean.keys()) for g in p["groups"]]
    return clean,groups

def modelbits(model,n):
    value=set(model)
    return sum(1<<i for i in range(n) if i+1 in value)
def assignment(bits,n):return [bool(bits&(1<<i)) for i in range(n)]
def matches(world,lit):return bool(world&(1<<(abs(lit)-1)))==(lit>0)
def source_ok(ids,groups):return all(set(ids).intersection(g) for g in groups)

class Task:
    def __init__(self,p):
        self.p=p;self.r,self.groups=clean(p);self.c=CNF(p);self.ids=sorted(self.r)
        self.opp=Solver(name="g3",bootstrap_with=[*self.c.cs,[-self.c.goal]])
    def check(self,ids):return source_ok(ids,self.groups) and not self.opp.solve(assumptions=[self.r[i] for i in ids])
    def status(self):
        if any(not g for g in self.groups):return "unavailable_source"
        with Solver(name="g3",bootstrap_with=self.c.cs) as solver:
            fixed=[self.r[i] for i in self.ids]
            if not solver.solve(assumptions=fixed):return "inconsistent"
            if self.opp.solve(assumptions=fixed):
                return "unknown" if solver.solve(assumptions=fixed+[self.c.goal]) else "opposite"
        return "ready"
    def delete(self,initial=None):
        picked=self.ids.copy() if initial is None else sorted(initial)
        for i in tuple(picked):
            trial=[j for j in picked if i!=j]
            if self.check(trial):picked=trial
        return picked
    def opposing(self,ids):
        if not self.opp.solve(assumptions=[self.r[i] for i in ids]):return None
        bits=modelbits(self.opp.get_model(),self.p["n"])
        # Maximize the retained positive evidence for this opposing model (MSS growth).
        known={i for i in self.ids if matches(bits,self.r[i])}
        for i in self.ids:
            if i not in known and self.opp.solve(assumptions=[self.r[j] for j in sorted(known|{i})]):
                bits=modelbits(self.opp.get_model(),self.p["n"])
                known.update(j for j in self.ids if matches(bits,self.r[j]))
        return bits
    def dual(self,cuts):
        if not cuts:return []
        lin={i:j for j,i in enumerate(self.ids,1)}
        f=WCNF()
        for edge in cuts:f.append([lin[i] for i in edge])
        for j in lin.values():f.append([-j],weight=1)
        with RC2(f,solver="g3") as eng:
            model=set(eng.compute())
        return [i for i,j in lin.items() if j in model]
    def ihs(self,update):
        best=self.delete()
        model_worlds=[];cuts=self.groups.copy()
        update(dict(status="bounded",proof=best,lower=0,worlds=[]))
        while True:
            proposed=self.dual(cuts);lb=len(proposed)
            if lb>=len(best):
                return dict(status="optimal",proof=best,lower=lb,worlds=model_worlds)
            world=self.opposing(proposed)
            if world is None:
                return dict(status="optimal",proof=proposed,lower=lb,worlds=model_worlds)
            edge=[i for i in self.ids if not matches(world,self.r[i])]
            assert edge and not set(edge)&set(proposed)
            cuts.append(edge);model_worlds.append(world)
            update(dict(status="bounded",proof=best,lower=lb,worlds=model_worlds))
    def optux(self):
        f=WCNF();top=self.c.top
        selectors={i:top+j for j,i in enumerate(self.ids,1)};top+=len(self.ids)
        modes=list(range(top+1,top+2+len(self.groups)));sem=modes[0]
        f.append(modes)
        for clause in self.c.cs+[[-self.c.goal]]:f.append([-sem,*clause])
        for i in self.ids:f.append([-sem,-selectors[i],self.r[i]])
        for g,mode in zip(self.groups,modes[1:]):
            for i in g:f.append([-mode,-selectors[i]])
        for i in self.ids:f.append([selectors[i]],weight=1)
        # Hard-unsatisfiable: empty source set already proves it.
        if self.check([]):return []
        with OptUx(f,solver="g3") as solver:
            answer=solver.compute()
        assert answer is not None
        return [self.ids[j-1] for j in answer]
    def bdd(self):
        lib=historical();diagram=lib.Diagram()
        def atom(i):return diagram.make(i-1,0,1)
        def gate(op,*xs):
            if op=="not":return diagram.apply("xor",xs[0],1)
            z=int(op=="and")
            for x in xs:z=diagram.apply(op,z,x)
            return z
        target=compile_expr(self.p["expr"],gate,atom,1,0)
        if not self.p["wanted"]:target=gate("not",target)
        for cl in self.p["domain"]:
            comp=gate("and",*(gate("not",atom(lit)) if lit>0 else atom(-lit) for lit in cl))
            target=gate("or",target,comp)
        obs=[-1]*self.p["n"];atom_ids={}
        lookup={i:j for j,i in enumerate(self.ids)}
        for i,lit in self.r.items():
            obs[abs(lit)-1]=int(lit>0)
            atom_ids.setdefault(abs(lit)-1,[]).append(i)
        families=diagram.cert(target,obs,True)
        # Each receipt names one physical source even when two express the same atom.
        result=set()
        for atomset in families:
            candidates={0}
            for j,indices in atom_ids.items():
                if atomset&(1<<j):
                    candidates={v|(1<<lookup[i]) for v in candidates for i in indices}
            result.update(candidates)
        for group in self.groups:
            result={v|(1<<lookup[i]) for v in result for i in group}
        best=min(result,key=lambda m:(m.bit_count(),m))
        return [i for i in self.ids if best&(1<<lookup[i])],len(families)
    def brute(self):
        p=self.p;opposing=[]
        for bits in range(1<<p["n"]):
            w=assignment(bits,p["n"])
            if all(any(matches(bits,l) for l in cl) for cl in p["domain"]) and boolean(p["expr"],w)!=bool(p["wanted"]):
                opposing.append(bits)
        for k in range(len(self.ids)+1):
            for picked in combinations(self.ids,k):
                if source_ok(picked,self.groups) and all(not all(matches(bits,self.r[i]) for i in picked) for bits in opposing):
                    return list(picked)
        raise ValueError("expected optimum")
