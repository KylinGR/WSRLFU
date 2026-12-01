"""Direct native-branch replay without the sequence solver, state compiler or author code."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'priced_archive_patrol'/'native'
SHIFTS=list(product((0.,.5),repeat=2))+[(.25,.25),(.1,.4),(.4,.1),(.15,.15)]
SCHEDULES={'late12':(0,12),'free-clock':(0,0),'dock-only':(4,None)}
METRICS=('loss','reads','time','correct','wrong','omitted')

def read(p):
    return json.loads(p.read_bytes())


def bank(split):
    rows={}
    for file in (DATA/split).glob('*/*.json'):
        r=read(file);rows[r['layout'],r['wing'],r['side_path'],r['root_delay'],r['side_delay'],r['route']]=r
    return rows


def direct(table,rows,service,fee):
    layouts=sorted({key[0] for key in rows})
    acc=np.zeros((len(layouts),len(SHIFTS),len(METRICS)))
    for i,w,l,u in product(layouts,(0,1),(0,1),(0,1)):
        bits=[l,u];seen=set();side=False;rd=sd=0;trail=[]
        def includes(command):
            return '/'.join(trail+[command]) in table
        while True:
            menu=[c for c in ('pass','wait','descend','side','read0','read1') if includes(c)]
            assert len(menu)==1
            a=menu[0]
            if a=='side':
                assert not side
                cue=rows[i,w,True,rd,0,'pass']['side']
                side=True;trail.append(f'side={cue}')
            elif a.startswith('read'):
                s=int(a[-1]);assert s not in seen;seen.add(s)
                early,late=SCHEDULES[service]
                if side:assert late is not None;sd+=late
                else:rd+=early
                trail.append(f'{a}={bits[s]}')
            else:
                break
        row=rows[i,w,side,rd,sd,a]; elapsed=row['elapsed'];src=row['source']
        acc[i,:,0]+=(elapsed+fee*len(seen)+90)/8
        acc[i,:,1]+=len(seen)/8;acc[i,:,2]+=elapsed/8;acc[i,:,5]+=1/8
        if not row['served'] or src<0:continue
        for item in row['receipt']:
            y=item['y']
            if y<0 or not includes(f'{a}/label={y}/emit'):continue
            good=bool(item['eligible']) and item['cargo']==y
            agrees=item['open']==bits[src]
            delta=np.array([d[src] for d in SHIFTS])
            prob=(1-delta if agrees else delta)/16
            acc[i,:,3 if good else 4]+=prob
            acc[i,:,5]-=prob
            acc[i,:,0]+=( -90 if good else 90)*prob
    return acc


def main():
    frozen=read(HERE/'frozen.json');fit=read(HERE/'fit.json');test=read(HERE/'results.json')
    assert sha256((HERE/'frozen.json').read_bytes()).hexdigest()==fit['policy_sha256']==test['policy_sha256']
    bounds=[];count=0;mixes=0;per_layout=0
    def check(v,w):
        bounds.append(float(np.max(np.abs(np.array(v)-np.array(w)))))
    for split in ('fit','test'):
        raw=bank(split)
        for key,t in frozen.items():
            s,f=key.split('/');f=int(f)
            pure=np.stack([direct(p,raw,s,f) for p in t['plans']])
            count+=pure.shape[0]
            if split=='fit':
                check(pure.mean(axis=1)[:,:,0],t['fit_cost_by_plan_by_shift'])
                if 'primitive_history_menus' in t:
                    for rec in t['primitive_history_menus'].values():
                        vs=np.stack([direct(p,raw,s,f) for p in rec['direct_menu']])
                        check(vs.mean(axis=1)[:,:,0],rec['direct_menu_train_loss'])
                continue
            for name,policy in t['methods'].items():
                stats=np.einsum('sp,plsm->lsm',np.array(policy)[:7],pure[:,:,:7,:])
                outputs=test['regimes'][key]['methods'][name]['per_shift']
                for j,row in enumerate(outputs):
                    check(stats[:,j,0],row['layout_loss']);per_layout+=len(stats)
                    for pos,m in enumerate(METRICS):
                        check(stats[:,j,pos].mean(),row['means'][m]);mixes+=1
    assert max(bounds)<1e-7,max(bounds)
    out={'independent_plan_split_replays':count,'mixture_metrics_compared':mixes,'paired_layout_losses_compared':per_layout,
         'maximum_absolute_discrepancy':max(bounds),'fits':576,'heldout':1152}
    (HERE/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
