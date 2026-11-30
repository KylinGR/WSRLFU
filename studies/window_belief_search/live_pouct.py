"""Post-registration implementation equivalence on the first six ORIGINAL layouts. Real-time search after each paid exposure."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
import argparse,hashlib,json,random,time,sys
import numpy as np
import pomdp_py as pom
from physical import HERE,SideWindow,layout
from planning import get_roots,SA,key
from optics import preview,decode
from search import Particle,Belief,ActionMenu,Generator
def boot():
    global sim,nodes,menu,model
    sim=SideWindow();bank=json.loads((HERE/'fit_records.json').read_bytes());nodes={};menu=ActionMenu();model=Generator()
    for ctr in ('signed','forecast'):
        roots=get_roots(bank,.875,ctr)
        for root in roots.values():
            family=list(root.flatten())
            for n in family:
                nodes[(ctr,n.h)]=n
                n.particles={w:Particle(n,w) for w in n.worlds}
                n.belief=Belief(n.particles.values(),n.weights.values())
                n.actions=tuple(pom.SimpleAction(a) for a in n.acts)
                if n.kind in ('front','side'):
                    if ctr=='forecast':roll='pass'
                    elif n.h[-1]:roll='wait'
                    elif n.kind=='front':roll='side'
                    else:roll='descend' if n.h[0]==31 else 'pass'
                else:roll=n.best_terminal()
                n.rollout=pom.SimpleAction(roll)
            for n in family:
                for w,particle in n.particles.items():
                    particle.transitions={}
                    for a in n.acts:
                        final=a in SA;obs='end' if final else n.next[a][w]
                        sp=particle if final else n.children[a][obs].particles[w]
                        particle.transitions[a]=(sp,pom.SimpleObservation(obs),-n.cost[a][w],32 if final else 1)
class Live:
    def __init__(self,ctr,lead,budget):
        self.ctr=ctr;self.h=(int(lead),);self.budget=budget;self.last=None;self.calls=[]
    def __call__(self,stage,receipt,clock):
        if stage=='front':self.h+=(int(preview(receipt)),)
        elif stage=='side':self.h+=('side',int(preview(receipt)))
        else:self.h+=(self.last,decode(receipt))
        n=nodes.get((self.ctr,self.h));fallback='unknown' if stage=='terminal' else 'pass'
        if n is None:
            a=fallback;num=0;cpu=0.;wall=0.
        else:
            stream=hashlib.sha256(str((1511500001,n.h)).encode()).digest();random.seed(int.from_bytes(stream[:8],'little'))
            agent=pom.Agent(n.belief,policy_model=menu,blackbox_model=model)
            solver=pom.POUCT(max_depth=8,num_sims=self.budget,discount_factor=1.,exploration_const=90.,rollout_policy=menu)
            start=time.perf_counter();cpu_start=time.process_time()
            a=solver.plan(agent).name;num=solver.last_num_sims
            wall=time.perf_counter()-start;cpu=time.process_time()-cpu_start
            assert num==self.budget
        self.calls.append(dict(stage=stage,history=self.h,action=a,simulations=num,cpu=cpu,wall=wall))
        self.last=a
        return SA.index(a)-1 if stage=='terminal' else a
def job(spec):
    i,typ,lead,ctr=spec;budget=4096;name=f'pouct{budget}_{ctr}';where=HERE/'live_pouct_raw'/f'{i:03d}'/f'{lead}_{typ}'/name
    cb=Live(ctr,lead,budget);row,tr=sim.run_branch(layout('test',i,typ,lead),cb,where);row['executor']=name;row['live_calls']=cb.calls
    (where/'episode.json').write_text(json.dumps(row,separators=(',',':'))+'\n');np.savez_compressed(where/'motion.npz',track=tr,carriage=np.asarray(sim.cart_log,np.float32))
    original=HERE/'online_raw'/f'{i:03d}'/f'{lead}_{typ}'/name;y=json.loads((original/'episode.json').read_bytes());plan=json.loads((HERE/'plans.json').read_bytes())['0.875'][name]
    with np.load(original/'motion.npz') as z:
        same_mov=np.array_equal(tr,z['track']) and np.array_equal(np.asarray(sim.cart_log,np.float32),z['carriage'])
    same_row=(y=={k:v for k,v in row.items() if k!='live_calls'})
    match=sum(plan.get(key(c['history']),'unknown' if c['stage']=='terminal' else 'pass')==c['action'] for c in cb.calls)
    return dict(i=i,typ=typ,lead=lead,ctr=ctr,mission_match=same_row,motion_match=same_mov,calls=len(cb.calls),matches=match,rollouts=sum(v['simulations'] for v in cb.calls),events=cb.calls)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=5);args=ap.parse_args();jobs=list(product(range(6),(0,1),(8,31),('signed','forecast')))
    with ProcessPoolExecutor(args.workers,initializer=boot) as ex:r=[f.result() for f in as_completed([ex.submit(job,j) for j in jobs])]
    r.sort(key=lambda x:(x['i'],x['typ'],x['lead'],x['ctr']));out=dict(episodes=len(r),mission_matches=sum(x['mission_match'] for x in r),motion_matches=sum(x['motion_match'] for x in r),calls=sum(x['calls'] for x in r),action_matches=sum(x['matches'] for x in r),rollouts=sum(x['rollouts'] for x in r),records=r)
    (HERE/'live_pouct.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print({k:v for k,v in out.items() if k!='records'})
if __name__=='__main__':main()
