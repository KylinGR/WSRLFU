"""Finite belief tree, with measured state transitions and optional masks in simulated search."""
from collections import defaultdict
import math
import random
from itertools import accumulate

ROOT = ('pass', 'wait', 'descend', 'side')
DIRECT = ROOT[:3]
LABELS = (-1,0,1)
NULL = 'null'

def price(row, label, contract):
    if not row['ok'] or label<0:
        return 90.
    supported = row['source'] and row['obs']==label
    return 180.*(label!=row['t'] or (contract=='signed' and not supported))

class Node:
    def __init__(self, bank, indices, prior, contract, path=(), side=False):
        self.worlds=tuple(indices)
        self.path=path
        self.side=side
        self.terminal=bool(path) and path[-1] in DIRECT
        self.actions=LABELS if self.terminal else DIRECT if side else ROOT
        weights=[prior if bank[i]['pass']['t'] else 1-prior for i in self.worlds]
        total=sum(weights)
        self.cdf=list(accumulate(w/total for w in weights))
        self.cost={}
        self.mean={}
        self.next={}
        self.children={}
        for a in self.actions:
            transitions={}
            charges={}
            for i in self.worlds:
                if self.terminal:
                    tag=('s_' if side else '')+path[-1]
                    obs=NULL
                    charge=price(bank[i][tag],a,contract)
                elif a=='side':
                    row=bank[i]['s_pass']; obs=row['side']; charge=row['sw']
                else:
                    row=bank[i][('s_' if side else '')+a]
                    obs=row['obs']; charge=row['time']-row['t0']-(row['sw'] if side else 0)
                charges[i]=charge; transitions[i]=obs
            self.cost[a]=charges; self.next[a]=transitions
            self.mean[a]=sum(charges[i]*w for i,w in zip(self.worlds,weights))/total
            if self.terminal:
                continue
            groups=defaultdict(list)
            for i,o in transitions.items():
                groups[o].append(i)
            groups[NULL]=self.worlds
            for o,group in groups.items():
                self.children[a,o]=Node(bank,group,prior,contract,(*path,a),side or a=='side')
        if self.terminal:
            self.best=min(LABELS,key=self.mean.get)
            self.risk=self.mean[self.best]

    def draw(self,rng):
        from bisect import bisect_left
        return self.worlds[min(bisect_left(self.cdf,rng.random()),len(self.worlds)-1)]

def roots(bank,prior,contract):
    sets=defaultdict(list)
    for i,tree in enumerate(bank):
        sets[tree['pass']['lead'],tree['pass']['front']].append(i)
    return {history:Node(bank,g,prior,contract) for history,g in sets.items()}

def exact(n):
    if n.terminal:
        return n.best,n.risk
    values={}
    for a in n.actions:
        current=n.mean[a]
        for (act,o),child in n.children.items():
            if act!=a or o==NULL:
                continue
            mass=sum(n.cdf[k]-(n.cdf[k-1] if k else 0.) for k,i in enumerate(n.worlds) if n.next[a][i]==o)
            current+=mass*exact(child)[1]
        values[a]=current
    winner=min(values,key=values.get)
    return winner,values[winner]

class Search:
    def __init__(self, mode, c, kappa, seed):
        self.mode=mode
        self.c=c
        self.kappa=kappa
        self.rng=random.Random(seed)
        self.tree={}
        self.calls=0
        self.risk_queries=0

    def options(self,n):
        if n.terminal or self.mode=='rho':
            return [(a,False) for a in n.actions]
        return [(a,masked) for a in n.actions for masked in (False,True)]

    def rollout(self,n,w):
        if n.terminal:
            if self.mode=='voi_explicit':
                self.calls+=1
                return -n.cost[self.rng.choice(n.actions)][w]
            self.risk_queries+=1
            return -n.risk
        a=self.rng.choice(n.actions)
        self.calls+=1
        if self.mode=='rho':
            w=n.draw(self.rng)
        o=n.next[a][w];child=n.children[a,o]
        now=n.mean[a] if self.mode=='rho' else n.cost[a][w]
        return -now+self.rollout(child,w)

    def visit(self,n,w):
        if n.terminal and self.mode!='voi_explicit':
            self.risk_queries+=1
            return -n.risk
        if n not in self.tree:
            options=self.options(n)
            self.rng.shuffle(options)
            self.tree[n]=[0,options,[0]*len(options),[0.]*len(options)]
            return self.rollout(n,w)
        node=self.tree[n]
        visits,options,counts,means=node
        if 0 in counts:
            ix=counts.index(0)
        elif self.mode=='rho':
            b=self.c*math.sqrt(math.log(max(visits,2)))
            ix=max(range(len(counts)),key=lambda i:means[i]+b/math.sqrt(counts[i]))
        else:
            b=self.c*visits**.25
            ix=max(range(len(counts)),key=lambda i:means[i]+b/math.sqrt(counts[i])-(self.kappa*abs(means[i]) if not options[i][1] and not n.terminal else 0.))
        a,masked=options[ix];node[0]+=1;counts[ix]+=1;self.calls+=1
        if n.terminal:
            ret=-n.cost[a][w]
        else:
            if self.mode=='rho':
                w=n.draw(self.rng)
            obs=NULL if masked else n.next[a][w]
            move=n.mean[a] if self.mode=='rho' else n.cost[a][w]
            ret=-move+self.visit(n.children[a,obs],w)
        means[ix]+=(ret-means[ix])/counts[ix]
        return ret

    def plan(self,n,budget):
        for _ in range(budget):
            self.visit(n,n.draw(self.rng))
        _,options,counts,means=self.tree[n]
        winner=max((i for i,k in enumerate(counts) if k),key=means.__getitem__)
        return options[winner][0]
