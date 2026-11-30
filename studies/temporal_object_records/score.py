"""Paired work-order costs, source-level uncertainty and warm reuse."""
import gzip,json
from pathlib import Path
from collections import Counter
from policy import CONTRACTS,answer
ROOT=Path(__file__).resolve().parent
METHODS=('early','late','uniform','fit_prior','fit_old_rgb','fit_both_rgb','copy_old','rgb_only','oracle','full')

def classify(out,ref):
    if not out:return 'withheld'
    return 'unverified' if not ref else 'correct' if ref==out else 'contradicted'
def count(jobs,method,cost):
    ctr=Counter();masks=set();cells=set();photos=set()
    for job in jobs:
        states=[v['state'] for v in job['reference']]
        for c,req in CONTRACTS.items():
            ref=answer(states,req)
            if method=='oracle':
                options=[job['events'][f'{c}/{cost}/{x}'] for x in ('early','late')]
                choose=min(options,key=lambda e:sum([1,cost][j] for j in e[1]))
                calls=[(choose,1)]
            elif method=='uniform':calls=[(job['events'][f'{c}/{cost}/{x}'],.5) for x in ('early','late')]
            else:calls=[(job['events'][f'{c}/{cost}/{method}'],1)]
            ctr['work_orders']+=1
            for (out,reads,rgb),w in calls:
                ctr[classify(out,ref)]+=w;ctr['comparisons_answered']+=w*bool(out)
                ctr['reported_negative']+=w*(out==-1);ctr['negative_contradicted']+=w*(out==-1 and ref==1);ctr['negative_unverified']+=w*(out==-1 and not ref)
                ctr['reported_positive']+=w*(out==1);ctr['positive_contradicted']+=w*(out==1 and ref==-1);ctr['positive_unverified']+=w*(out==1 and not ref)
                ctr['old_reads']+=w*(0 in reads);ctr['current_reads']+=w*(1 in reads);ctr['old_rgb']+=w*(0 in rgb);ctr['current_rgb']+=w*(1 in rgb)
                ctr['verifier_charge']+=w*sum([1,cost][j] for j in reads)
                ctr['exactly_one_target_read']+=w*(len(reads)==1)
                ctr['settled_without_current_target_row']+=w*(out!=0 and 1 not in reads)
                ctr['settled_with_old_only_despite_audit_current_unknown']+=w*(out!=0 and reads==[0] and not states[1])
                ctr['settled_without_old_target_row']+=w*(out!=0 and 0 not in reads)
                if w==1:
                    for side in reads:
                        source=tuple(job['sources'][side]);masks.add(source);cells.add((source,job['target']))
                    for side in rgb:photos.add(tuple(job['sources'][side]))
    out=dict(ctr);out['warm_distinct_target_entries']=len(cells) if method!='uniform' else None;out['warm_distinct_whole_masks']=len(masks) if method!='uniform' else None;out['warm_distinct_rgb']=len(photos) if method!='uniform' else None
    return out
def panel(jobs):
    def group(what):
        by={}
        for q in jobs:by.setdefault(q[what],[]).append(q)
        return {k:{m:count(qs,m,1) for m in METHODS} for k,qs in sorted(by.items())}
    out={}
    for field in ('state','loose','tight'):
        bycat={};byroom={};all_counts=Counter();per_contract={k:Counter() for k in CONTRACTS}
        for j in jobs:
            p,q=[x[field] for x in j['reference']];k=f'{p}/{q}';all_counts[k]+=1;bycat.setdefault(j['target'],Counter())[k]+=1;byroom.setdefault(j['room'],Counter())[k]+=1
            for name,req in CONTRACTS.items():per_contract[name][str(answer([p,q],req))]+=1
        out[field]=dict(paired_signs=dict(all_counts),by_target=bycat,by_room=byroom,order_truth=per_contract)
    out['policies']={str(k):{m:count(jobs,m,k) for m in METHODS} for k in (1,2)};out['policies_by_target']=group('target');out['policies_by_room']=group('room')
    per_contract={}
    for c in CONTRACTS:
        per_contract[c]={}
        for m in ('early','late','fit_prior','fit_old_rgb','fit_both_rgb','copy_old','rgb_only'):
            counts=Counter()
            for j in jobs:
                y,ar,rgb=j['events'][f'{c}/1/{m}'];s=[k['state'] for k in j['reference']];counts[classify(y,answer(s,CONTRACTS[c]))]+=1;counts['reads']+=len(ar);counts['current_reads']+=(1 in ar);counts['left_current_unread_after_decisive_answer']+=int(bool(y) and 1 not in ar)
            per_contract[c][m]=dict(counts)
    out['per_contract']=per_contract
    return out
if __name__=='__main__':
    d=json.loads(gzip.decompress((ROOT/'decisions.json.gz').read_bytes()))
    full={k:panel(jobs) for k,jobs in d['panels'].items()}
    (ROOT/'results.json').write_text(json.dumps(full,sort_keys=True,indent=2)+'\n')
