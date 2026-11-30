"""Finite empirical POMDP. Every world has six actual trajectories, one per feasible path."""
from itertools import accumulate
from collections import defaultdict,Counter
from bisect import bisect_left
import random,hashlib,math
from records import report_cost
from optics import preview,decode

ACTS=('pass','wait','descend')
SA=('unknown','carton','drum')
def entropy(masses):
    total=sum(masses)
    return -sum(x/total*math.log2(x/total) for x in masses if x>0)
class Node:
    def __init__(self,h,worlds,raw,weights,contract,masked=False):
        self.h=h;self.worlds=worlds;self.raw=raw;self.children={};self.next={};self.cost={};self.contract=contract
        total=sum(weights[w] for w in worlds)
        self.weights={w:weights[w]/total for w in worlds}
        self.kind=h[-2] if len(h)>2 else 'front'
        if self.kind in ('front','side'):
            self.acts=ACTS+('side',) if self.kind=='front' else ACTS
            for a in self.acts:
                groups=defaultdict(list);self.next[a]={};self.cost[a]={}
                for w in worlds:
                    if a=='side':
                        row=raw[w]['s_pass'];obs=0 if masked else row['side'];inc=row['sw']
                    else:
                        row=raw[w][('s_' if self.kind=='side' else '')+a];obs=row['obs'];inc=row['time']-row['t0']-(row['sw'] if self.kind=='side' else 0)
                    self.next[a][w]=obs;self.cost[a][w]=inc;groups[obs].append(w)
                self.children[a]={o:Node((*h,a,o),group,raw,weights,contract,masked) for o,group in groups.items()}
        else:
            self.acts=SA
            tag=('s_' if len(h)==6 else '')+self.kind
            for a in SA:
                answer=SA.index(a)-1
                self.cost[a]={w:report_cost(raw[w][tag],answer,contract) for w in worlds}
    def mean(self,values):return sum(p*values[w] for w,p in self.weights.items())
    def future(self,a,func):
        return sum(sum(self.weights[w] for w in child.worlds)*func(child) for child in self.children[a].values())
    def flatten(self):
        yield self
        for group in self.children.values():
            for child in group.values():yield from child.flatten()
    def hbits(self,target):
        groups=Counter()
        for w,p in self.weights.items():
            row=self.raw[w]['pass'];groups[(row['i'],row['t']) if target=='full' else row['t']]+=p
        return entropy(list(groups.values()))
    def best_terminal(self):return min(self.acts,key=lambda a:self.mean(self.cost[a]))
def get_roots(raw,prior,contract,masked=False):
    groups=defaultdict(list);weights={}
    for w,tree in enumerate(raw):
        r=tree['pass'];groups[(r['lead'],r['front'])].append(w);weights[w]=prior if r['t'] else 1-prior
    return {h:Node(h,g,raw,weights,contract,masked) for h,g in groups.items()}
def key(h):return '/'.join(str(z) for z in h)
def solve(roots,method):
    policy={};values={};details={}
    def recurse(n):
        if n.kind not in ('front','side'):
            action=n.best_terminal();v=n.mean(n.cost[action])
            if method.startswith('info_'):v=90*n.hbits(method[5:])
            policy[key(n.h)]=action;return v
        costs={}
        for a in n.acts:
            for c in n.children[a].values():values[key(c.h)]=recurse(c)
            costs[a]=n.mean(n.cost[a])+n.future(a,lambda c:values[key(c.h)])
        unrestricted_side=costs.get('side');blind=None
        if n.kind=='front':
            if method=='no_side':costs.pop('side')
            if method=='blind_side' or method=='exact':
                fixed={a:n.mean(n.cost['side'])+n.future('side',lambda c:details[key(c.h)]['q'][a]) for a in ACTS}
                blind=min(fixed,key=fixed.get);blind_value=fixed[blind]
                if method=='blind_side':costs['side']=blind_value
            else:blind_value=None
        if n.kind=='front' and method=='force_side':action='side'
        elif method=='exposure':
            if n.kind=='front':action='wait' if n.h[-1] else 'side'
            else:action='wait' if n.h[-1] else ('descend' if n.h[0]==31 else 'pass')
        else:action=min(costs,key=costs.get)
        if method=='blind_side' and n.kind=='front' and action=='side':
            for c in n.children['side'].values():policy[key(c.h)]=blind
        policy[key(n.h)]=action
        details[key(n.h)]={'q':costs,'chosen':action}
        if n.kind=='front' and method=='exact':
            details[key(n.h)].update(blind_side=blind_value,jensen=blind_value-unrestricted_side,
                                      net=min(costs[a] for a in ACTS)-unrestricted_side,
                                      side_item_mi=n.hbits('item')-n.future('side',lambda c:c.hbits('item')),
                                      side_full_mi=n.hbits('full')-n.future('side',lambda c:c.hbits('full')))
        return costs[action]
    for n in roots.values():recurse(n)
    return policy,details
class Controller:
    def __init__(self,plan,lead):
        self.plan=plan;self.h=(int(lead),);self.act=None
    def __call__(self,stage,features,clock):
        if stage=='front':
            self.h+= (int(preview(features)),);self.act=self.plan.get(key(self.h),'pass');return self.act
        if stage=='side':
            self.h+= ('side',int(preview(features)));self.act=self.plan.get(key(self.h),'pass');return self.act
        self.h+=(self.act,decode(features));return SA.index(self.plan.get(key(self.h),'unknown'))-1
def apply(tree,plan):
    base=tree['pass'];h=(base['lead'],base['front']);act=plan.get(key(h),'pass');first=act
    if act=='side':
        h+=('side',tree['s_pass']['side']);act=plan.get(key(h),'pass')
    tag=('s_' if first=='side' else '')+act
    row=tree[tag];h+=(act,row['obs']);answer=SA.index(plan.get(key(h),'unknown'))-1
    return row,first,act,answer

def expand_masked(policy):
    result=dict(policy)
    for h,a in policy.items():
        fields=h.split('/')
        if len(fields)>=4 and fields[2]=='side' and fields[3]=='0':
            fields[3]='1';result['/'.join(fields)]=a
    return result
