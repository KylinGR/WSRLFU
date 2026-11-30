"""Score after all native closed-loop action logs exist; masks never enter the paid-read path."""
from pathlib import Path
from collections import Counter,defaultdict
import json,gzip,sys,argparse
import numpy as np
from geometry import H,TRAIN
from planner import ORDERS,POLICIES,WRONG,ABSTAIN,METER
from trial import outcome
def main():
    from sensor import get,mask_receipt
    from freeze import check
    check()
    p=argparse.ArgumentParser();p.add_argument('tar',type=Path);a=p.parse_args()
    jobs={j['id']:j for j in json.loads((H/'geometry.json').read_bytes())['jobs'] if j['home'] not in TRAIN}
    logs=[json.loads(line) for path in sorted(H.glob('live_*.jsonl.gz')) for line in gzip.open(path,'rt')]
    assert len(logs)==len(jobs)*len(POLICIES)*len(ORDERS)
    assert len({(r['id'],r['policy'],r['q']) for r in logs})==len(logs)
    gold={};receipts={}
    with a.tar.open('rb') as file:
        for key,j in jobs.items():
            gold[key]={k:mask_receipt(get(file,n['gold']),(320,240)) for k,n in j['views'].items()}
    by=defaultdict(list);paired={};counts=Counter();movement=defaultdict(lambda:Counter())
    met=('earned','unsupported','deferred','reads','m','moved','loss','true','false','indeterminate')
    for r in logs:
        j=jobs[r['id']];g=gold[r['id']];q=r['q'];policy=r['policy'];answer=r['response']
        status=outcome(r,g); counts['wrong_observation_time']+=0
        labels=[]
        for k in ORDERS[q]:
            if g[k]['ref']=='N':continue
            labels=[k] if g[k]['ref']=='P' else ['?'];break
        true=(labels or ['none'])[0]
        keys=r['purchased']; assert keys[0]=='F' and len(set(keys))==len(keys) and len(keys)<=4 and ('M' not in keys or keys[-1]=='M')
        assert abs(r['meters']-(j['path_m'] if 'M' in keys else 0))<1e-9
        for k in keys:
            signature=(r['id'],k)
            if signature in receipts:assert receipts[signature]==r['readings'][k]
            receipts[signature]=r['readings'][k]
        val=[status=='supported',status=='unsupported',status=='defer',len(keys),r['meters'],'M' in keys,
             len(keys)+METER*r['meters']+(WRONG if status=='unsupported' else ABSTAIN if status=='defer' else 0.),
             answer is not None and true==answer,answer is not None and true!='?' and true!=answer,
             answer is not None and true=='?']
        by[policy].append(val)
        paired[(r['id'],policy,q)]=val
        movement[policy][q+':'+(r['query_views'] or ['defer'])[0]]+=1
    detail={n:dict(zip(met,np.mean(z,axis=0).tolist())) for n,z in by.items()}
    arr={}
    for cmp in ('fixed_scan','query_blind','same_first','evidence_graph','coverage','local_only','pass'):
        for stat in ('loss','earned','reads','m'):
            d={k:float(np.mean([paired[k,cmp,q][met.index(stat)]-paired[k,'contingent',q][met.index(stat)] for q in ORDERS])) for k in jobs}
            arr[(cmp,stat)]=d
    # Sampling whole recording trajectories within each house preserves the three
    # observed households. Weight each route equally within a bootstrap resample.
    rng=np.random.default_rng(1485903217);keys=list(jobs); homes=sorted({j['home'] for j in jobs.values()})
    sequences=sorted({j['sequence'] for j in jobs.values()})
    w=np.zeros((20000,len(sequences)),dtype=int)
    for h in homes:
        ix=[i for i,s in enumerate(sequences) if any(j['home']==h and j['sequence']==s for j in jobs.values())]
        draw=rng.choice(ix,(20000,len(ix)),replace=True)
        for i in ix:w[:,i]=(draw==i).sum(axis=1)
    nc=np.array([sum(j['sequence']==s for j in jobs.values()) for s in sequences]); effects={}
    for (cmp,m),d in arr.items():
        s=np.array([sum(v for k,v in d.items() if jobs[k]['sequence']==seq) for seq in sequences])
        ci=np.quantile((w@s)/(w@nc),[.0125,.9875])
        effects.setdefault(cmp,{})[m]=dict(mean=float(np.mean(list(d.values()))),interval=ci.tolist())
    paths={}
    for p in POLICIES:
        sample=[r for r in logs if r['policy']==p];qr={(r['id'],r['q']):r for r in sample}
        dif=Counter(); bysite=defaultdict(list)
        for k,j in jobs.items():
            for suffix in ('left','right'):
                l=qr[k,'local_'+suffix];a0=qr[k,'away_'+suffix]
                dif['matched_semantic_pairs']+=1
                dif['different_first_action']+=(l['query_views'] or ['defer'])[0]!=(a0['query_views'] or ['defer'])[0]
                dif['different_final_physical_position']+=l['meters']!=a0['meters']
                dif['different_physical_path_or_purchased_camera_sequence']+=l['query_views']!=a0['query_views']
            for q in ORDERS:bysite[j['home']].append(paired[k,p,q])
        paths[p]=dict(semantic_intervention=dif,home={h:dict(zip(met,np.mean(v,axis=0).tolist())) for h,v in bysite.items()})
    out=dict(training_routes=71,test_routes=len(jobs),test_homes=homes,source_recordings=sequences,
        q_per_route=len(ORDERS),online_trials=len(logs),real_time_rgb_inferences=sum(len(r['purchased']) for r in logs),
        unique_acquired_frames=len(receipts),status=detail,effects=effects,matched=paths,first_actions=movement,
        two_registered_loss_comparisons_pass=all(effects[p]['loss']['interval'][0]>0 for p in ('fixed_scan','query_blind')),
        geometry=dict(net_m=np.quantile([j['net_m'] for j in jobs.values()],[0,.5,1]).tolist(),
                     path_m=np.quantile([j['path_m'] for j in jobs.values()],[0,.5,1]).tolist(),
                     source_s=np.quantile([j['source_s'] for j in jobs.values()],[0,.5,1]).tolist()))
    (H/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    (H/'gold.json').write_text(json.dumps(gold,separators=(',',':'))+'\n')
    print(out['real_time_rgb_inferences'],{k:effects[k]['loss'] for k in ('fixed_scan','query_blind')},flush=True)
if __name__=='__main__':main()
