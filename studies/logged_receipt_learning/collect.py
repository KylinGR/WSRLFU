from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import argparse,json,sys
import numpy as np
from design import H,SRC,BASE,N,A,TAGS,verify,save
sys.path.insert(0,str(SRC))
from trace_test import LoggedScene
import native
from optics import preview,decode
def boot(split):
    global sim,reg,policy
    sim=LoggedScene();reg=json.loads((H/'registry.json').read_bytes())[split];native.BASE['current_logged_study']=BASE[split]
    policy=json.loads((H/'policy.json').read_bytes())['policies']['logged_576_dp'] if split=='test' else None
def draw(u,choices,p):
    k=min(np.searchsorted(np.cumsum(p),u,side='right'),len(p)-1);return choices[k],p[k]
def handler(executor,settings,logs):
    state={}
    def choose(stage,f,clock):
        if stage in ('front','side'):
            receipt=next((a for a in reversed(sim.receipts) if a['kind']==stage),None)
            bit=int(preview(f)) if receipt and receipt['turned'] else -1
            if stage=='front':
                state.update(front=bit,side=-2)
                if executor=='random':a,p=draw(settings['root_draw'],(*A,'side'),(1/6,1/6,1/6,.5))
                elif executor=='online':a=policy['front'].get(str(bit),{}).get('first','pass');p=1.
                else:a='side' if executor.startswith('s_') else executor;p=1.
                state['action']=a
            else:
                state['side']=bit
                if executor=='random':a,p=draw(settings['side_draw'],A,(.20,.55,.25) if bit==1 else (.20,.25,.55))
                elif executor=='online':a=policy['front'].get(str(state['front']),{}).get('next',{}).get(str(bit),'pass');p=1.
                else:a=executor[2:];p=1.
                state['action']='s_'+a
            logs.append(dict(stage=stage,p=float(p),bit=bit,a=a));return a
        obs=decode(f) if f is not None else -1
        answer=obs if executor!='online' else policy['validator'].get(str(obs),-1)
        logs.append(dict(stage='terminal',p=1.,bit=obs,a=answer));return answer
    return choose
def run(spec):
    split,i,g,c,names=spec;rg=reg[i];cfg=native.spec('current_logged_study',i,g,c,'fixed_optics')
    assert cfg['seed']==rg['seed']
    for executor in names:
        loc=H/'raw'/split/f'{i:03d}'/(f'{g}_{c}' if split=='test' else 'assigned')/executor
        if (loc/'episode.json').exists() and (loc/'motion.npz').exists():continue
        loc.mkdir(parents=True,exist_ok=True);logs=[]
        result,tr=sim.run_branch(cfg,handler(executor,rg,logs),loc);result.update(executor=executor,call_log=logs)
        np.savez_compressed(loc/'motion.npz',track=tr,carriage=np.asarray(sim.cart_log,np.float32))
        tmp=loc/'episode.tmp';tmp.write_text(json.dumps(result,separators=(',',':'))+'\n');tmp.replace(loc/'episode.json')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('split',choices=N);ap.add_argument('--workers',type=int,default=34);x=ap.parse_args();split=x.split
    verify('design_lock.json')
    if split=='test':verify('evaluation_lock.json')
    else:assert not (H/'raw/test').exists()
    reg=json.loads((H/'registry.json').read_bytes())[split];jobs=[]
    for rr in reg:
        i=rr['index']
        if split=='test':jobs.extend([(split,i,g,t,(*TAGS,'online')) for g,t in product((0,1),repeat=2)])
        else:jobs.append((split,i,rr['shutter'],rr['cargo'],('random',) if split=='logged' else TAGS))
    with ProcessPoolExecutor(x.workers,initializer=boot,initargs=(split,)) as pool:
        for j,f in enumerate(as_completed([pool.submit(run,k) for k in jobs]),1):
            f.result()
            if j%48==0 or j==len(jobs):print(split,j,'/',len(jobs),flush=True)
    save(H/(split+'_complete.json'),dict(utc=datetime.now(timezone.utc).isoformat(),physical_worlds=len(jobs),integrations=sum(len(z[-1]) for z in jobs)))
if __name__=='__main__':main()
