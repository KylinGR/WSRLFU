"""Score every assigned run on stable physical truth and votes tied to the audited source mesh."""
from pathlib import Path
from collections import Counter
import hashlib,json
import numpy as np
H=Path(__file__).resolve().parent;MODES=('normal','dim','texture','mount');N=24
def read(p):return json.loads(p.read_bytes())
def endpoint(x):return 1 if abs(x)<.10 else 0 if abs(x-1.68)<.10 else -1
def status(r,field):
    if not r['service']:return 'motor_failure'
    vals=r['reads'];truth=[endpoint(a['rail_actual']) for a in vals[:2]]
    low,high,n=r['current_stability_20ms']
    if len(truth)!=2 or -1 in truth or n<1 or endpoint(low)!=truth[1] or endpoint(high)!=truth[1]:return 'world_unsettled'
    assert truth==[r['config']['old'],r['config']['new']]
    if r['declared']<0:return 'unknown'
    if bool(r['declared'])!=(r['target'] in truth):return 'wrong'
    verified=[]
    for t,a in enumerate(truth):
        choices=[vals[0]] if t==0 else vals[1:]
        received=any(v['turned'] and v[field][a]>=20 and endpoint(v['rail_actual'])==a and sign(v['feat'])==a for v in choices)
        verified.append(a if received and r['final_memory'][t]==a else -1)
    return 'supported' if ((r['target'] in verified) if r['declared'] else verified==[1-r['target']]*2) else 'true_unsupported'
P=read(H.parent/'onboard_visual_patrol_pilot/fit.json')['threshold']
def sign(v):
    o,b,n,w=v
    if n<P[3] or w<7:return -1
    if o>=max(5,P[0]*w*w):return 1
    if b>=max(5,P[1]*w*w) and o<max(3,P[2]*w*w):return 0
    return -1
def run():
    data={};out={};arr={};all_checks=Counter()
    for mode in MODES:
        by=Counter();arm=[Counter(),Counter()];eff=[];pairs=Counter()
        for i in range(N):
            counts=Counter()
            for w in range(4):
                rows=[read(H/'test_raw'/mode/f'{i:03d}'/f'w{w}'/f't{t}'/'mission.json') for t in (0,1)]
                key=(i,w);sig=[tuple((r['kind'],r['sha']) for r in a['reads'][:2]) for a in rows]
                pairs['paired_histories']+=1;pairs['same_initial_hashes']+=(sig[0]==sig[1]);pairs['switch_return']+=rows[0]['returned']!=rows[1]['returned']
                pairs['identical_preprefix_and_switch']+=sig[0]==sig[1] and rows[0]['returned']!=rows[1]['returned']
                if mode=='normal':data[key]=rows[0]['config']
                else:assert data[key]==rows[0]['config']
                for t,r in enumerate(rows):
                    assert r['mode']==mode and r['target']==t
                    s=status(r,'source_votes');lo=status(r,'audit_pixels_clear_occupied');reads=r['reads']
                    u=Counter({s:1,'assigned':1,'returned':int(r['returned']),'elapsed_total':r['elapsed'],'purchased':sum(v['turned'] for v in reads),'loose_supported':int(lo=='supported'),'issued':int(r['service'] and r['declared']>=0),'left_current_unknown_but_supported':int(s=='supported' and not r['returned'] and r['final_memory'][1]<0)})
                    for ix,v in enumerate(reads):
                        if v['turned']:
                            a=sign(v['feat']);truth=endpoint(v['rail_actual'])
                            u['signed_fields']+=a>=0;u['unknown_fields']+=a<0
                            u['contradictory_signed_fields']+=a>=0 and a!=truth;u['inadequate_mesh_source_fields']+=a>=0 and (a!=truth or v['source_votes'][a]<20)
                    by.update(u);arm[t].update(u);counts.update(u)
            eff.append([counts['supported']/8,counts['returned']/8,counts['elapsed_total']/8])
        def report(c):
            return dict(counts=dict(c),supported_rate=c['supported']/c['assigned'],unsupported_per_issued=(c['wrong']+c['true_unsupported'])/c['issued'] if c['issued'] else None,average_simulated_seconds=c['elapsed_total']/c['assigned'])
        out[mode]=dict(all=report(by),by_work_order={('ever_clear','ever_occupied')[i]:report(c) for i,c in enumerate(arm)},semantic_intervention=dict(pairs));arr[mode]=np.asarray(eff)
    ix=np.random.default_rng(1495295).integers(0,N,(20000,N))
    for mode in MODES[1:]:
        delta=arr[mode]-arr['normal'];ci=np.quantile(delta[ix].mean(axis=1),[.025,.975],axis=0)
        out[mode]['paired_change_vs_normal']={k:dict(point=float(delta.mean(axis=0)[i]),within_layout_ci95=ci[:,i].tolist()) for i,k in enumerate(('supported_fraction','return_fraction','mean_simulated_seconds'))}
    (H/'results.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print({k:(v['all']['counts'].get('supported',0),v['all']['counts'].get('unknown',0),v['all']['counts'].get('wrong',0),v['all']['counts'].get('returned',0)) for k,v in out.items()})
if __name__=='__main__':run()
