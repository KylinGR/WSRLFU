"""Independent certificate audit using question truth over completions, no policy or diagnosis imports."""
from itertools import product
from pathlib import Path
import json,hashlib,sys,argparse,gzip
from collections import Counter,defaultdict
H=Path(__file__).resolve().parent
ORDERS=dict(local_left='LRM',local_right='RLM',away_left='MLR',away_right='MRL')
def read(p):return json.loads(p.read_bytes())
def determined(q,visible):
    """A non-guessing report exists iff its value is invariant over all completions of verified facts."""
    results=set()
    for bits in product((0,1),repeat=3):
        complete=dict(zip('LRM',bits))
        if any(complete[k]!=v for k,v in visible.items()):continue
        value=(any(bits) if q=='exists' else next((k for k in ORDERS[q] if complete[k]),'none'))
        results.add(value)
    return len(results)==1
def check(stats,results):
    counts=defaultdict(Counter);reasons=Counter()
    for row in stats['test']:
        for typ,v in [('reference',{k:int(t=='P') for k,t in zip('LRM',row['reference']) if t!='I'}),('detector',{k:int(t=='P') for k,t,b in zip('LRM',row['token'],row['qualified']) if b})]:
            for q in [*ORDERS,'exists']:
                ans={s:determined(q,{k:x for k,x in v.items() if k in s}) for s in ('','L','R','M','LR','LM','RM','LRM')}
                c=counts[q+'_'+typ];c['jobs']+=1;c['all']+=ans['LRM'];c['origin_only']+=ans['LR'];c['move_immediately']+=ans['M'];c['needs_destination']+=ans['LRM'] and not ans['LR'];c['needs_a_side_before_departure']+=ans['LRM'] and not ans['M']
                for n in (1,2,3):c['reads_at_most_'+str(n)]+=any(out for s,out in ans.items() if len(s)<=n)
    assert {q:dict(c) for q,c in counts.items()}==results['eligibility_by_work_order']
    G=sum(c['all'] for q,c in counts.items() if q.endswith('_reference') and not q.startswith('exists'))
    D=sum(c['all'] for q,c in counts.items() if q.endswith('_detector') and not q.startswith('exists'))
    for p,rec in results['all_policies'].items():
        bins=rec['partition'];assert bins['reference_insufficient']==348-G and bins['detector_insufficient']==G-D and bins['supported']==rec['issued']['supported']
        assert sum(bins.values())==348 and D==bins['missed_purchase']+bins['unused_proof']+bins['supported']
    return dict(route_count=len(stats['test']),matched_named_orders=348,reference_ceiling=G,detector_ceiling=D,method_count=8,independently_recomputed_order_statistic_cells=sum(map(len,counts.values())),completion_worlds_per_subset=8)
def native(tar,res,stats):
    old=H.parent/'active_vision_patrol';sys.path.insert(0,str(old));from audit import raw,masks,intersect
    geom=read(old/'geometry.json');logs=defaultdict(dict)
    for p in sorted(old.glob('live_*.jsonl.gz')):
        for line in gzip.open(p,'rt'):
            z=json.loads(line);logs[z['id']][(z['q'],z['policy'])]=z
    jobs=[j for j in geom['jobs'] if j['id'] in logs]
    assert len(jobs)==87
    counts=defaultdict(Counter);fulls=defaultdict(Counter);sw=Counter();total=0;sha=0;pairs=0
    with tar.open('rb') as f:
        for j,s in zip(jobs,stats['test']):
            gold={};rec={};checks={};validity={}
            for k,n in j['views'].items():
                b=raw(f,n['im']);dig=hashlib.sha256(b).hexdigest();r,box=masks(raw(f,n['gold']));rec[k]=(dig,r,box)
                if r in 'NP':gold[k]=int(r=='P')
            for (q,p),z in logs[j['id']].items():
                total+=1
                for k,obs in z['readings'].items():
                    d,g,bb=rec[k];assert obs['rgb_sha256']==d;sha+=1
                    t='P' if obs['score']>=.70 else 'N' if obs['score']<=.20 else 'U'
                    valid=(g==t=='N' or g==t=='P' and any(intersect(obs['box'],b)>=.3 for b in bb));v=(t,valid)
                    assert checks.get(k,v)==v;checks[k]=v
            for i,k in enumerate('LRM'):
                assert rec[k][1]==s['reference'][i] and checks[k]==(s['token'][i],bool(s['qualified'][i]))
            detector={k:int(v=='P') for k,(v,ok) in checks.items() if k in 'LRM' and ok}
            for (q,p),z in logs[j['id']].items():
                bought=set(z['purchased']);reference={k:v for k,v in gold.items() if k in 'LRM'}
                now={k:v for k,v in detector.items() if k in bought};can=determined(q,detector);got=determined(q,now)
                supported=z['response'] is not None and all(k in detector and k in bought for k in z['certificate'])
                b='reference_insufficient' if not determined(q,reference) else 'detector_insufficient' if not can else 'missed_purchase' if not got else 'unused_proof' if not supported else 'supported'
                counts[p][b]+=1
            for side in ('left','right'):
                qs=['local_'+side,'away_'+side];rs=[logs[j['id']][(q,'contingent')] for q in qs]
                ms=['M' in z['purchased'] for z in rs]
                if len(set(ms))==1:continue
                pairs+=1
                for typ,allsite in [('reference',{k:v for k,v in gold.items() if k in 'LRM'}),('detector',detector)]:
                    for label,avail in [('any_path',['LRM','LRM']),('given_chosen_endpoints',['LRM' if m else 'LR' for m in ms]),('using_purchased_fields',[r['purchased'] for r in rs])]:
                        sw[typ+'_both_possible_'+label]+=all(determined(q,{k:v for k,v in allsite.items() if k in mask}) for q,mask in zip(qs,avail))
    for p,c in counts.items():assert all(c[k]==v for k,v in res['all_policies'][p]['partition'].items())
    assert all(res['matched_endpoint_pairs'][k]==v for k,v in sw.items())
    return dict(complete_raw_route_ledgers=total,purchased_frame_hashes=sha,source_view_masks=len(jobs)*4,endpoint_switches=pairs,counterfactual_endpoint_cells_checked=len(sw),all_decomposition_cells_checked=len(counts)*5)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--source-tar',type=Path);args=a.parse_args()
    s=read(H/'inputs/action_statistics.json');r=read(H/'diagnosis.json');a=check(s,r)
    if args.source_tar:
        b=native(args.source_tar,r,s);(H/'native_audit.json').write_text(json.dumps(b,indent=2)+'\n');print(b)
    (H/'offline_audit.json').write_text(json.dumps(a,indent=2)+'\n');print(a)
