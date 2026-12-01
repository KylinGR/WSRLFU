"""Closed-loop decisions at real simulator times with current-only terminal readout."""
from itertools import product
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys,hashlib
import numpy as np
from PIL import Image
from model import HERE,Planner,merge,load
from registry import SIZES
from native_run import PricedPatrol,config,features,decode,digest,mj
class LivePatrol(PricedPatrol):
    def capture(self,x,y,cam,kind,folder):
        features_used=super().capture(x,y,cam,kind,folder)
        if kind=='cargo':
            channel=0 if cam=='nearcam' else 1
            camera,pose,turned=self._audit_poses[-1]
            if turned:
                last=self.d.qpos.copy()
                self.d.qpos[:]=pose;mj.mj_forward(self.model,self.d)
                photo=self.render_signature(camera,self.current_optics[channel])
                self.d.qpos[:]=last;mj.mj_forward(self.model,self.d)
                Image.fromarray(photo).save(folder/'transmitted.png')
                observed=int(decode(features(photo)))
                declaration=self.reader(observed)
                self.signed=dict(y=observed,label=declaration,photo=digest(photo),camera=camera,time=self.tape[-1]['time'])
        return features_used
def worlds():
    rng=np.random.default_rng(280854209);keys=[]
    for i,g in product(range(SIZES['live']),range(2)):
        cargos=rng.permutation([0,1,0,1])
        for j,h in enumerate(product((0,1),repeat=2)):
            now=tuple(int(b^(rng.random()<.15)) for b in h)
            keys.append((i,g,int(cargos[j]),h,now))
    return keys
def boot():
    global robot,planner
    robot=LivePatrol();planner=Planner(merge(load('fit')),'late12',8,.15)
def execute(pair):
    world,method=pair;i,g,c,h,now=world
    out=HERE/'native'/'live'/f'{i:03}_{g}_{c}_{h[0]}{h[1]}_{now[0]}{now[1]}'/method
    out.mkdir(parents=True,exist_ok=True);target=out/'episode.json'
    if target.exists():return
    last=[];robot.current_optics=now;robot.signed=None
    def choose(context,signal,cache,nroot,nside):
        sig=None if context=='front' else signal
        state=(sig,nroot*planner.early,nside*planner.late,cache.get(0,-1),cache.get(1,-1))
        a=planner.action(method,state)
        if a in ('pass','wait','descend'):last[:]=[a,planner.leaf(state,a)[1]]
        return a
    def reader(observed):
        return observed if observed>=0 and last[1][observed] else -1
    robot.reader=reader
    row=robot.execute(config('live',i,g,c),choose,h.__getitem__,(planner.early,planner.late),out,True)
    row.update(world=world,method=method,live=robot.signed)
    (out/'episode.tmp').write_text(json.dumps(row,separators=(',',':'))+'\n');(out/'episode.tmp').replace(target)
def verify():
    by={};counts={};N=0;same=0;paired=[]
    for f in sorted((HERE/'native/live').glob('*/*/episode.json')):
        r=json.loads(f.read_bytes());i,g,c,h,now=r['world'];s=r['source'];q=r['live'];y=q['label'] if q else -1
        orig=next((x for x in r['receipt'] if s>=0 and x['cargo']==c and x['open']==now[s]),None)
        if orig:
            assert q and orig['sha']==q['photo'] and orig['y']==q['y']
            assert digest(np.asarray(Image.open(f.parent/'transmitted.png')))==q['photo']
        else:assert not q
        status='omitted' if y<0 or not r['served'] else 'correct' if y==c and orig['eligible'] else 'wrong'
        seen={};reads=0
        for v in r['events']:
            if not v['a'].startswith('read'):continue
            j=int(v['a'][-1]);assert j not in seen;seen[j]=True;reads+=1
            assert v['value']==h[j] and abs(v['elapsed'][1]-v['elapsed'][0]-(0 if v['stage']=='front' else 12))<1.e-7
        cost=r['elapsed']+8*reads+{'omitted':90,'correct':0,'wrong':180}[status]
        name=r['method'];j=counts.setdefault(name,dict(trajectories=0,correct=0,wrong=0,omitted=0,fees=0,total_loss=0.,time=0.))
        j['trajectories']+=1;j[status]+=1;j['total_loss']+=cost;j['time']+=r['elapsed'];j['fees']+=8*reads
        key=(f.parent.parent.name,tuple((a['stage'],a['a']) for a in r['events']))
        trace=(r['track'],r['carriage'],r['elapsed'],q['photo'] if q else None,y)
        if key in by:
            assert by[key]==trace;same+=1
        by[key]=trace;N+=1
        paired.append(dict(world=f.parent.parent.name,method=name,actions=[x['a'] for x in r['events']],status=status,cost=cost,reads=reads))
    assert N==72
    for v in counts.values():v['mean_loss']=v['total_loss']/v['trajectories']
    obj=dict(integrations=N,unique_worlds=24,unique_layouts=3,same_path_independent_rerun_matches=same,summary=counts,rows=paired)
    (HERE/'live_results.json').write_text(json.dumps(obj,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='verify':verify()
    else:
        with ProcessPoolExecutor(int(sys.argv[1]),initializer=boot) as pool:
            list(pool.map(execute,product(worlds(),('joint','one_total','legacy'))))
