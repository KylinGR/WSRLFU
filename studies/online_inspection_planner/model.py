"""Finite paid-receipt POMDP. The public state is a history of action/observed-value pairs."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
MATCH=HERE.parent/'matched_station_move'
CELLS=(('together','raw'),('together','verdict'),('split','raw'),('split','verdict'),
       ('together','grade'),('split','grade'))
ACTIONS=('D','A','B','F')
FIT=json.loads((MATCH/'fit.json').read_bytes())
P=FIT['p']; C=FIT['neutral_c']; K=FIT['neutral_K']
PARTS={'A':0,'B':1}

def grade(word,site):
    return ((word>>(2*PARTS[site]))&3).bit_count()

def receipt(record):
    if record is None or not record['turned']:return 8
    return sum((x if x in (0,1) else 2)*3**i for i,x in enumerate(record['bits']))

@lru_cache(None)
def native(split,geo):
    out=[]
    for f in sorted((MATCH/(split+'_raw')).glob('layout_*.json')):
        env=json.loads(f.read_bytes());rs=env['geometries'][geo]
        costs={t:(r['seconds'],r['service']) for t,r in rs.items()}
        reads={}
        for t,row in rs.items():
            e,l=t.split('|')
            seq=row['late_reads'] if l else row['early_reads']
            if l or e:
                last=(l or e)[-1]
                item=next((r for r in seq if r['side']==PARTS[last]),None)
                reads[t]=receipt(item)
        out.append((env['config']['world'],costs,reads))
    return out

class PublicNode:
    def __init__(self,history,weights):
        self.history=history;self.weights=weights
        self.actions=();self.children={};self.paths={}

class Environment:
    def __init__(self,cell,split):
        self.geo,self.contract=CELLS[cell];self.graded=self.contract=='grade'
        self.layouts=list(range(16)) if self.graded else native(split,self.geo)
        self.base=K/2 if self.graded else sum(r[1]['|'][0] for r in self.layouts)/len(self.layouts)
        self.nodes={}
        self.root=self.build((),{i:1/len(self.layouts) for i in range(len(self.layouts))})

    def build(self,h,weights):
        node=PublicNode(h,weights);self.nodes[h]=node
        phase=False;early='';late='';observed={}
        for act,o in h:
            if act=='D':phase=True;continue
            if phase:late+=act
            else:early+=act
            observed[act]=o
        # Information used to stop or roll out consists solely of the history and public posterior.
        if self.graded:
            masses=[0.,0.,0.]
            for w,p in weights.items():masses[max(grade(w,'A'),grade(w,'B'))]+=p
            node.known=max(masses)>=1-1.e-11
            node.report=masses.index(max(masses)) if 120*(1-max(masses))<=60 else None
        else:
            bits=[2]*4
            for site,o in observed.items():
                j=2*PARTS[site];bits[j:j+2]=[o%3,o//3]
            node.known=(2 not in bits) or (self.contract=='verdict' and 1 in bits)
            node.report=(tuple(bits) if self.contract=='raw' else 1 in bits) if node.known else None
        if phase:
            eligible=[s for s in 'AB' if s not in late and (self.graded or s not in early)]
            node.actions=tuple(['F']+([] if node.known else eligible))
        else:
            eligible=[s for s in ('AB' if self.geo=='together' else 'A') if s not in early]
            node.actions=tuple(['D']+([] if node.known else eligible))
        node.rollout=node.actions[0]
        if phase and not node.known:
            # At dispatch the upstairs station is locally accessible. If both are downstairs
            # or neither action wins on travel, deterministic A-first breaks the tie.
            priority='BA' if self.geo=='split' else 'AB'
            node.rollout=next((a for a in priority if a in node.actions),'F')
        def terminal(w,requested):
            tag=early+'|'+late
            if not self.graded:
                word,costs,_=self.layouts[w]
                time,served=costs[tag]
                truth=tuple((word>>j)&1 for j in range(4))
                truth=truth if self.contract=='raw' else any(truth)
                correct=(not requested) or (node.known and node.report==truth)
                return time-costs['|'][0]+120*(not (served and correct))
            floors=[1]+[int(self.geo=='split' and s=='B') for s in late]+[1]
            price=C*len(early)+2*C*len(late)+K/2*sum(abs(a-b) for a,b in zip(floors,floors[1:]))
            if requested:
                actual=max(grade(w,'A'),grade(w,'B'))
                price+=60 if node.report is None else 120*(node.report!=actual)
            return price
        for action in node.actions:
            masses=defaultdict(dict);individual={}
            for w,weight in weights.items():
                if action=='F':
                    outcomes=((1.,-1,terminal(w,True)),)
                elif action=='D':
                    outcomes=((1-P,-1,terminal(w,False)),(P,1,0.))
                elif not self.graded:
                    tag=early+('|' if phase else action+'|')+(late+action if phase else '')
                    outcomes=((1.,self.layouts[w][2][tag],0.),)
                elif phase:
                    outcomes=((1.,grade(w,action),0.),)
                else:
                    y=grade(w,action)
                    outcomes=tuple((.8 if o==y else .1,o,0.) for o in range(3))
                individual[w]=outcomes
                for mass,o,_ in outcomes:
                    if o!=-1:masses[o][w]=weight*mass
            node.children[action]={}
            for o,probs in sorted(masses.items()):
                total=sum(probs.values());child=self.build(h+((action,o),),{w:v/total for w,v in probs.items()})
                node.children[action][o]=(total,child)
            node.paths[action]=individual
        return node


def value(node,choices=None,policy=None):
    vals={}
    for a in node.actions if policy is None else [policy(node)]:
        te=sum(node.weights[w]*m*c for w,outs in node.paths[a].items() for m,o,c in outs if o==-1)
        vals[a]=te+sum(p*value(child,choices,policy) for p,child in node.children[a].values())
    if choices is not None:choices[node.history]=vals
    return min(vals.values())


def named(q):
    return min(q,key=lambda a:round(q[a],9))

def direction(a):
    return 'pass' if a=='D' else 'start'
