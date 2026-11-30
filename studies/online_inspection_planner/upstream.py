"""Bind the published pomdp_py PO-UCT solver to the same generative action interface."""
from bisect import bisect_left
import hashlib
import itertools
import random
import time

import pomdp_py as pom
from model import ACTIONS

# Names and observation numbers are public. Neither location noise nor latent world ids
# are properties of the action menu or rollout policy.
A={name:pom.SimpleAction(name) for name in ACTIONS}
O={i:pom.SimpleObservation(i) for i in range(-1,9)}

class Particle(pom.State):
    def __init__(self,node,w):
        self.node=node;self.w=w

class Belief(pom.GenerativeDistribution):
    def __init__(self,states,weights):
        self.states=states;self.weights=list(itertools.accumulate(weights))
    def random(self):
        return self.states[bisect_left(self.weights,random.random()*self.weights[-1])]

class Feasible(pom.RolloutPolicy):
    def get_all_actions(self,state=None,history=None):
        return state.node.compiled_actions
    def rollout(self,state,history=None):
        return A[state.node.rollout]

class BlackBox(pom.BlackboxModel):
    def sample(self,state,action):
        outcomes=state.table[action.name]
        if len(outcomes)==1:return outcomes[0][1]
        u=random.random()
        for limit,transition in outcomes:
            if u<limit:return transition
        return outcomes[-1][1]

class Online:
    def __init__(self,env):
        self.env=env;self.policy=Feasible();self.generator=BlackBox()
        for n in env.nodes.values():
            n.compiled_actions=tuple(A[a] for a in n.actions)
            n.particles={w:Particle(n,w) for w in n.weights}
            n.belief=Belief(list(n.particles.values()),list(n.weights.values()))
        for n in env.nodes.values():
            for w,state in n.particles.items():
                state.table={}
                for a in n.actions:
                    limit=0;outs=[]
                    for prob,o,cost in n.paths[a][w]:
                        limit+=prob
                        # A terminal semi-Markov jump ends the finite episode without repeated terminal reward.
                        sp=state if o==-1 else n.children[a][o][1].particles[w]
                        outs.append((limit,(sp,O[o],-cost,32 if o==-1 else 1)))
                    state.table[a]=tuple(outs)
    def action(self,n,budget,c,seed):
        random.seed(seed)
        agent=pom.Agent(n.belief,policy_model=self.policy,blackbox_model=self.generator)
        search=pom.POUCT(max_depth=8,num_sims=budget,discount_factor=1.,exploration_const=c,rollout_policy=self.policy)
        start=time.perf_counter();cpu=time.process_time()
        a=search.plan(agent).name
        cpu=time.process_time()-cpu;wall=time.perf_counter()-start
        assert search.last_num_sims==budget
        return a,(cpu,wall)

def stream(seed,cell,budget,history):
    key=str((seed,cell,budget,history)).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8],'little')
