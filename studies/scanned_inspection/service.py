"""Execute competing patrols from a common pose. The policy has no access to audit masks or unchosen images."""
from pathlib import Path
import argparse,json
from itertools import product
from hashlib import sha256
import numpy as np
from planner import ACTIONS,MODES,PAIRS,READ,METRE,Empirical,calibrate,pack

POLICIES=('specific','shared_first','fixed','greedy','stay')
def load_trees(folder):
    return [json.loads(p.read_bytes()) for p in sorted(folder.glob('*/*.json'))]
def write_atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,separators=(',',':'))+'\n');tmp.replace(path)
def locked_bank(trees):
    fit=calibrate(trees);models={pair:Empirical(trees,fit,pair) for pair in PAIRS}
    for model in models.values():model.fit_fixed()
    return models,{'precision':fit,'fixed':{'+'.join(pair):model.fixed for pair,model in models.items()},'calibration_scenes':sorted({t['scene'] for t in trees}),'trees':len(trees)}
def decide(model,pair,mode,policy,path,symbols):
    return model.action(path,[pack(x,pair) for x in symbols],mode,policy)
def finish(model,pair,mode,path,rows):
    public=[{'symbol':r['symbol']} for r in rows]
    proof=model.proof(public,mode)
    grounded=bool(proof is not None and all(rows[i]['localized'][c] for i,c in zip(proof,pair)))
    cost=READ*len(path)+METRE*sum(r['travel'] for r in rows[1:])
    return {'path':path,'proof':proof,'supported':grounded,'unsupported':bool(proof is not None and not grounded),
            'return_utility':float((1 if grounded else -1 if proof is not None else 0)-cost),
            'metres':sum(r['travel'] for r in rows[1:]),'net_displacement':float(np.linalg.norm(np.array(rows[-1]['pose'][:3])-rows[0]['pose'][:3])),'collided_steps':sum(r['blocked'] for r in rows)}
def patrol(models,world):
    all_jobs=[(pair,mode,policy) for pair,mode,policy in product(PAIRS,MODES,POLICIES)]
    active={k:'' for k in all_jobs};inputs={};out={}
    for depth in range(4):
        requested=sorted(set(active.values()))
        if not requested:break
        # Each route suffix was chosen before its RGB image and audit masks were materialized.
        fresh=world(requested);assert set(fresh)==set(requested)
        inputs.update(fresh);following={}
        for key,path in active.items():
            pair,mode,policy=key;model=models[pair]
            rows=[inputs[path[:i]] for i in range(len(path)+1)]
            action=decide(model,pair,mode,policy,path,[r['symbol'] for r in rows])
            if action=='stop':
                out['/'.join(['+'.join(pair),mode,policy])]=finish(model,pair,mode,path,rows)
            else:
                assert action in ACTIONS and depth<3
                following[key]=path+action
        active=following
    assert not active and len(out)==len(all_jobs)
    return {'paths':inputs,'jobs':out}

class LiveWorld:
    def __init__(self,cam,conn,seed):
        self.cam=cam;self.conn=conn;self.states={'':(cam.initial(seed),0.,0)}
    def __call__(self,paths):
        from receipts import receipt
        out={}
        for start in range(0,len(paths),8):
            batch=paths[start:start+8]
            for path in batch:
                if path:self.states[path]=self.cam.follow(self.states[path[:-1]][0],path[-1])
            observations=[self.cam.observe(self.states[path][0]) for path in batch]
            self.conn.send([rgb for rgb,_ in observations])
            result=self.conn.recv()
            for path,(rgb,seg),p in zip(batch,observations,result):
                state,metres,collisions=self.states[path]
                out[path]=receipt(rgb,seg,self.cam.categories,p,state,metres,collisions)
        return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('operation',choices=['fit','live','replay'])
    p.add_argument('training',type=Path);p.add_argument('--fit',type=Path,required=True);p.add_argument('--scene')
    p.add_argument('--base',type=Path);p.add_argument('--socket',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--trees',type=Path);p.add_argument('--seed',type=int);p.add_argument('--count',type=int)
    a=p.parse_args();models,fit=locked_bank(load_trees(a.training))
    if a.operation=='fit':write_atomic(a.fit,fit);return
    assert json.loads(json.dumps(fit))==json.loads(a.fit.read_bytes())
    if a.operation=='replay':
        for t in load_trees(a.trees):
            group=patrol(models,lambda paths:{k:t['paths'][k] for k in paths})
            write_atomic(a.out/t['scene']/(str(t['seed'])+'.json'),{'scene':t['scene'],'seed':t['seed'],**group})
        return
    from multiprocessing.connection import Client
    from camera import Camera
    from inspect_scene import locations
    cam=Camera(*locations(a.scene,a.base))
    conn=Client(str(a.socket),family='AF_UNIX')
    for seed in range(a.seed,a.seed+a.count):
        target=a.out/a.scene/(str(seed)+'.json')
        if target.exists():continue
        group=patrol(models,LiveWorld(cam,conn,seed))
        write_atomic(target,{'scene':a.scene,'seed':seed,**group})
        print(a.scene,seed,len(group['paths']),flush=True)
    conn.send(None);conn.close();cam.close()
if __name__=='__main__':main()
