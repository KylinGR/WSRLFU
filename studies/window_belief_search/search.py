"""Use the public pomdp_py.POUCT implementation without changing its search algorithm."""
import hashlib,random
from itertools import accumulate
from bisect import bisect_left
import pomdp_py as pom
from planning import key,SA
class Particle(pom.State):
    def __init__(self,n,w):self.n=n;self.w=w
class Belief(pom.GenerativeDistribution):
    def __init__(self,particles,p):self.particles=list(particles);self.cdf=list(accumulate(p))
    def random(self):return self.particles[bisect_left(self.cdf,random.random()*self.cdf[-1])]
class ActionMenu(pom.RolloutPolicy):
    def get_all_actions(self,state=None,history=None):return state.n.actions
    def rollout(self,state,history=None):return state.n.rollout
class Generator(pom.BlackboxModel):
    def sample(self,state,action):return state.transitions[action.name]
def solve_pouct(roots,budget):
    policy={};menu=ActionMenu();generator=Generator()
    for root in roots.values():
        nodes=list(root.flatten())
        for n in nodes:
            n.particles={w:Particle(n,w) for w in n.worlds}
            n.belief=Belief(n.particles.values(),n.weights.values())
            n.actions=tuple(pom.SimpleAction(a) for a in n.acts)
            if n.kind in ('front','side'):
                # A deployable rollout using the present public view, notice and contract.
                if n.contract=='forecast':a='pass'
                elif n.h[-1]:a='wait'
                elif n.kind=='front':a='side'
                else:a='descend' if n.h[0]==31 else 'pass'
            else:a=n.best_terminal()
            n.rollout=pom.SimpleAction(a)
        for n in nodes:
            for w,particle in n.particles.items():
                particle.transitions={}
                for a in n.acts:
                    terminal=a in SA;obs='end' if terminal else n.next[a][w]
                    successor=particle if terminal else n.children[a][obs].particles[w]
                    particle.transitions[a]=(successor,pom.SimpleObservation(obs),-n.cost[a][w],32 if terminal else 1)
        for n in nodes:
            seed=hashlib.sha256(str((1511500001,n.h)).encode()).digest();random.seed(int.from_bytes(seed[:8],'little'))
            agent=pom.Agent(n.belief,policy_model=menu,blackbox_model=generator)
            solver=pom.POUCT(max_depth=8,num_sims=budget,discount_factor=1.,exploration_const=90.,rollout_policy=menu)
            policy[key(n.h)]=solver.plan(agent).name
            assert solver.last_num_sims==budget
    return policy
