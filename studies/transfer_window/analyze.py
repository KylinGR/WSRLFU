from pathlib import Path
from collections import Counter
import numpy as np
import json,sys,hashlib
from logic import ACTIONS,fit_bank,decision,loss,state,initial_supported,clear_preview
HERE=Path(__file__).resolve().parent
def load(split):
    d={}
    for p in sorted((HERE/(split+'_raw')).glob('*/*/*/episode.json')):
        r=json.loads(p.read_bytes());c=r['assignment'];d[c['layout'],c['lead'],c['cargo'],r['policy']]=r
    return d
def fit():
    d=load('fit');assert len(d)==288 and not (HERE/'test_raw').exists()
    b=fit_bank(list(d.values()));p=HERE/'bank.json';p.write_text(json.dumps(b,sort_keys=True,separators=(',',':'))+'\n')
    (HERE/'bank.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'\n')
def score():
    d=load('test');assert len(d)==1920
    model=json.loads((HERE/'bank.json').read_text());layout=np.arange(80);rng=np.random.default_rng(1503397);ix=rng.integers(0,80,(20000,80))
    groups={};per={};names=(*ACTIONS,'late','certificate','bayes','coarse','schedule','fixed');table={};closure=Counter()
    for name in names:
        g=Counter();cl=[];ss={}
        for i in layout:
            tmp=[]
            for l in (5.,26.):
                levy=[]
                for b in (0,1):
                    k=name
                    if name in ('coarse','schedule','fixed'):
                        q=d[i,l,b,'pass']['receipts'];f=q[1]['f'] if len(q)>1 else [0]*5;k=decision(model,f,l,name)
                    r=d[i,l,b,k];z=state(r);g[z]+=1;g['initial_source']+=initial_supported(r);g['action_'+r['action']]+=1
                    g['partial_initial_only']+=int(z=='unknown' and initial_supported(r));g['elapsed']+=r['elapsed'];levy.append(loss(r))
                    cell=f'{"open" if i%2==0 else "blocked"}_{int(l)}';v=ss.setdefault(cell,Counter());v['assigned']+=1;v[z]+=1;v['partial']+=int(z=='unknown' and initial_supported(r))
                tmp.append(np.mean(levy))
            cl.append(tmp)
        per[name]=np.asarray(cl);g['mean_seconds']=g.pop('elapsed')/320;table[name]=dict(totals=dict(g),mean_loss=float(per[name].mean()),cells={k:dict(v) for k,v in ss.items()})
    chosen=per['certificate'];fixed=np.stack([per[k] for k in ACTIONS],axis=-1)
    def envelope(a):return np.min(a,axis=-1).mean(axis=-1)
    gain=envelope(fixed.mean(axis=0))-chosen.mean()
    gm=envelope(fixed[ix].mean(axis=1))-chosen[ix].mean(axis=(1,2))
    comp={}
    for name in names:
        diff=(per[name]-chosen).mean(axis=1);comp[name]=[float(diff.mean()),*np.quantile(diff[ix].mean(axis=1),[.025,.975]).tolist()]
    for i in layout:
        for l in (5.,26.):
            rows=[d[i,l,b,'late'] for b in (0,1)];closure['assigned_type_pairs']+=1
            obs=[[q for q in r['receipts'] if q['kind'] in ('late_upper','window')] for r in rows]
            if not all(r['completed'] for r in rows) or not all(len(v)==2 and all(q['turned'] for q in v) for v in obs):continue
            closure['complete_type_pairs']+=1
            clear=all(abs(q['rail']-1.68)<.10 and sum(q['source_pixels'][:2])==0 for v in obs for q in v)
            eq=all(q['f']==z['f'] for q,z in zip(*obs));pix=all(q['raw_sha']==z['raw_sha'] for q,z in zip(*obs));closure['zero_visibility']+=int(clear);closure['prior_lost_joint']+=int(clear and eq);closure['identical_both_late_images']+=int(pix)
    group=table['certificate'];g=group['totals'];ok=True
    for name in ('wait','descend'):
        for cell,v in table[name]['cells'].items():
            available=('open' in cell) if name=='wait' else cell.endswith('26')
            rate=v.get('supported',0)/v['assigned'];ok&=rate>=.85 if available else rate<=.10
    gates=[bool(ok),g.get('supported',0)/320>=.68 and (g.get('wrong',0)+g.get('true_unsupported',0))/320<=.03 and group['cells']['blocked_5']['partial']>=.85*80,float(np.quantile(gm,.05))>2,closure['prior_lost_joint']>=.9*160]
    out=dict(layouts=80,jobs_per_policy=320,native=1920,policies=table,paired_loss_excess_over_certificate=comp,schedule_hindsight_envelope_saving=[float(gain),float(np.quantile(gm,.05)),*np.quantile(gm,[.025,.975]).tolist()],closure=dict(closure),gates=gates,joint_pass=all(gates))
    (HERE/'results.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':fit() if sys.argv[1]=='fit' else score()
