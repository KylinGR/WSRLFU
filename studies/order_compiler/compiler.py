"""Compile bounded propositional orders and return all inclusion-minimal sufficient acquired sources."""
from functools import lru_cache
from itertools import combinations,product

def quote(i):return ('site',i)
def neg(a):return ('not',a)
def conj(*a):return ('and',*a)
def disj(*a):return ('or',*a)
A,B,C=map(quote,range(3))
def ordered_existence(values):
    return disj(*(conj(*(tuple(neg(s) for s in values[:i])+(site,))) for i,site in enumerate(values)))
def menus():
    direct=disj(A,C)
    return {'sighting':(disj(A,B,C),ordered_existence((A,B,C))),
            'missing':(disj(neg(A),neg(B),neg(C)),ordered_existence((neg(A),neg(B),neg(C)))),
            'endpoints':(direct,disj(conj(B,direct),conj(neg(B),direct)))}
def truth(expr, values):
    op,*args=expr
    if op=='site':return bool(values[args[0]])
    if op=='not':return not truth(args[0],values)
    result=(truth(a,values) for a in args)
    return (all if op=='and' else any)(result)
def minimize(masks):
    values=set(masks)
    return frozenset(m for m in values if not any(k!=m and (k&m)==k for k in values))
def join(left,right):
    return minimize(a|b for a in left for b in right)

class Diagram:
    """An interned ordered diagram with terminals 0 and 1 and a standard binary apply operation."""
    def __init__(self):
        self.nodes=[None,None];self.index={};self.cache={}
    def make(self,site,lo,hi):
        if lo==hi:return lo
        key=site,lo,hi
        if key not in self.index:
            self.index[key]=len(self.nodes);self.nodes.append(key)
        return self.index[key]
    def apply(self,op,a,b):
        key=op,a,b
        if key in self.cache:return self.cache[key]
        if a<2 and b<2:
            value=int({'and':bool(a and b),'or':bool(a or b),'xor':a!=b}[op])
        else:
            var=min(self.nodes[k][0] for k in (a,b) if k>=2)
            def children(k):
                return self.nodes[k][1:] if k>=2 and self.nodes[k][0]==var else (k,k)
            al,ah=children(a);bl,bh=children(b)
            value=self.make(var,self.apply(op,al,bl),self.apply(op,ah,bh))
        self.cache[key]=value
        return value
    def compile(self,expr):
        op,*args=expr
        if op=='site':return self.make(args[0],0,1)
        if op=='not':return self.apply('xor',self.compile(args[0]),1)
        node=int(op=='and')
        for arg in args:node=self.apply(op,node,self.compile(arg))
        return node
    def cert(self,node,observations,wanted):
        @lru_cache(None)
        def descend(k):
            if k<2:return frozenset([0]) if k==wanted else frozenset()
            var,lo,hi=self.nodes[k]
            a,b=descend(lo),descend(hi)
            skip=join(a,b)
            v=observations[var]
            return minimize(list(skip)+[(1<<var)|m for m in (a,b)[v]]) if v>=0 else skip
        return descend(node)
def syntax(expr,obs,wanted):
    op,*args=expr
    if op=='site':return frozenset([1<<args[0]]) if obs[args[0]]==wanted else frozenset()
    if op=='not':return syntax(args[0],obs,1-wanted)
    need_all=(op=='and')==bool(wanted)
    masks=frozenset([0]) if need_all else frozenset()
    for child in args:
        family=syntax(child,obs,wanted)
        masks=join(masks,family) if need_all else minimize(masks|family)
    return masks
def enumerate_proofs(expr,obs,wanted):
    fixed=[i for i,s in enumerate(obs) if s>=0];masks=[]
    for count in range(len(fixed)+1):
        for chosen in combinations(fixed,count):
            unknown=[i for i in range(len(obs)) if i not in chosen]
            all_same=True
            for assignment in product((0,1),repeat=len(unknown)):
                v=list(obs)
                for i,s in zip(unknown,assignment):v[i]=s
                if truth(expr,v)!=wanted:all_same=False;break
            if all_same:masks.append(sum(1<<i for i in chosen))
    return minimize(masks)
def materialize(proof,obs):
    for value in (0,1):
        masks=proof(obs,value)
        if masks:
            options=[tuple(i for i in range(len(obs)) if m&(1<<i)) for m in masks]
            return value,min(options,key=lambda t:(len(t),t))
    return None,()
