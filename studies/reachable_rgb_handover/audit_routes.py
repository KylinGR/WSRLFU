"""Independent tree compiler and exact finite-catalog rank for the two registered handovers.

The self-check does not open any experimental records. The full check expects completed frozen
calibration, both sets of privately produced numerical observations, and the released test summary.
"""
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from math import comb, isfinite
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'route_witness_audit'))
from compiler import tree_choices

G={0:{1:1},1:{0:1,2:1},2:{1:1}}
ROUTES=(3,7)
CHANNELS=('context','target','raw','blind')
LOSSES=('truth','reachable','all_subsets','inventory')
QUESTIONS=('exists','first')


def ranks(n,m):
    # Draw the top tail without replacement from n calibration plus m test positions.
    allowed=m//20;best=0;tail=Fraction()
    for r in range(1,n+1):
        size=allowed+r
        lo=max(0,size-m);hi=min(r-1,n,size)
        p=Fraction(sum(comb(n,i)*comb(m,size-i) for i in range(lo,hi+1)),comb(n+m,size))
        if p>Fraction(1,20):break
        best=r;tail=p
    return {'batch':n+1-best,'marginal':((n+1)*19+19)//20},float(tail),float(p)


def possible(labels,q):
    if q=='exists':
        out=set()
        if 1 not in labels:out.add(0)
        if any(x!=0 for x in labels):out.add(1)
        return out
    out=set()
    for i,s in enumerate(labels):
        if s!=0 and 1 not in labels[:i]:out.add(i)
    if 1 not in labels:out.add(3)
    return out


def candidates(sign,grade,level,q):
    state=[s if g>=level else -1 for s,g in zip(sign,grade)]
    if q=='exists':
        pos=sorted((i for i,s in enumerate(state) if s==1),key=lambda i:(-grade[i],i))
        if pos:return tuple(((1,(i,)),(i,)) for i in pos)
        if state==[0]*3:return (((0,(0,1,2)),(0,1,2)),)
        return ()
    for i in range(3):
        if state[i]==-1:return ()
        if state[i]==1:
            prefix=tuple(range(i+1))
            return (((i,prefix),prefix),)
    return (((3,(0,1,2)),(0,1,2)),)


@lru_cache(None)
def terrain(records):
    answer=[]
    for end in (1,2):
        ids=tree_choices(G,0,end,end,records)
        assert len(ids)<=1
        answer.append(next(iter(ids),None))
    return tuple(answer)


def on_mask(records,mask):
    return next((claim for claim,req in records if all(mask&(1<<i) for i in req)),None)


def judge(record,known,sign,gold,match):
    if record is None:return 'abstain'
    val,prefix=record
    if val not in known:return 'wrong'
    if len(known)>1:return 'indeterminate'
    if any(sign[i]!=gold[i] or (sign[i]==1 and not match[i]) for i in prefix):return 'true_unsupported'
    return 'supported'


def columns(r,ch,c):
    bank=r['channels'][ch]
    return ([row[c] for row in bank['sign']],[row[c] for row in bank['grade']],
            [row[c] for row in r['gold']],[v[c]>=.50 for v in r['iou']])


def entrance(r,ch,counts,primary):
    out=[0]*4
    for c in range(3):
        sign,grade,gold,match=columns(r,ch,c)
        active={s for s in grade if s>=0}
        for q in QUESTIONS:
            known=possible(gold,q)
            for level in sorted({0,1000,1001}|active):
                records=candidates(sign,grade,level,q)
                ids=terrain(records)
                truth_bad=route_bad=all_bad=False
                for mask in range(8):
                    a=on_mask(records,mask)
                    primary_a=primary.answer(sign,grade,level,mask,q)
                    assert (a if a is not None else (None,()))==primary_a
                    status=judge(a,known,sign,gold,match)
                    assert status==primary.status(primary_a,q,sign,tuple(gold),[int(x) for x in match])
                    if mask in ROUTES:
                        assert ids[ROUTES.index(mask)]==a
                        route_bad |= status not in ('abstain','supported')
                        truth_bad |= status in ('wrong','indeterminate')
                    all_bad |= status not in ('abstain','supported')
                    counts['representative_mask_claim_status_checks']+=1
                raw=any(s>=0 and g>=level and (s!=ref or (s==1 and not ok)) for s,g,ref,ok in zip(sign,grade,gold,match))
                for i,b in enumerate((truth_bad,route_bad,all_bad,raw)):
                    if b:out[i]=max(out[i],level+1)
            counts['implied_integer_level_mask_checks']+=1002*8
    assert out==primary.scores(r,ch)
    return out


def deployed(row,ch,level):
    result={'adaptive':Counter(),'full':Counter()};byq={k:{q:Counter() for q in QUESTIONS} for k in result}
    family=Counter()
    for c in range(3):
        sign,grade,gold,match=columns(row,ch,c)
        for q in QUESTIONS:
            a,b=terrain(candidates(sign,grade,level,q))
            for schedule in result:
                if schedule=='full':
                    reads=3
                elif a is not None or level==1001:
                    reads=2
                elif q=='exists' or all(sign[j]==0 and grade[j]>=level for j in (0,1)):
                    reads=3
                else:reads=2
                reply=b if reads==3 else a
                tag=judge(reply,possible(gold,q),sign,gold,match)
                pos=bool(reply is not None and ((q=='exists' and reply[0]==1) or (q=='first' and reply[0]!=3)))
                v=Counter({tag:1,'reads':reads,'jobs':1,'early_supported':int(tag=='supported' and reads==2),
                           'supported_positive':int(tag=='supported' and pos)})
                result[schedule].update(v);byq[schedule][q].update(v)
            if a is not None and b is not None and a[0]==b[0] and a[1]!=b[1]:
                family['same_answer_switched_witness']+=1
                first=judge(a,possible(gold,q),sign,gold,match); second=judge(b,possible(gold,q),sign,gold,match)
                family[first+'->'+second]+=1
    return result,byq,family


def verify_geometry(reference_dir,rows,registry):
    classes=('chair','sofa','toilet'); summary=Counter();worst=0.
    for r in rows:
        vid=registry[r['visit_id']]
        path=reference_dir/(vid+'.reference.json')
        if not path.exists():
            assert all(r['missing']) and all(v==-1 for row in r['gold'] for v in row)
            summary['unavailable_reference_visits']+=1;continue
        frames=json.loads(path.read_bytes())
        for i,f in enumerate(frames):
            for j,c in enumerate(classes):
                proposal=r['box'][i][j]
                valid=len(proposal)==4 and all(isfinite(x) for x in proposal) and min(proposal)>=0 and proposal[2]>proposal[0] and proposal[3]>proposal[1]
                truth={'positive':1,'negative':0,'indeterminate':-1}[f['gold'][c]]
                assert truth==r['gold'][i][j]
                vals=[]
                for box in f['boxes'][c] if valid else ():
                    w=max(0,min(proposal[2],box[2])-max(proposal[0],box[0]));h=max(0,min(proposal[3],box[3])-max(proposal[1],box[1]))
                    a=(proposal[2]-proposal[0])*(proposal[3]-proposal[1])
                    b=(box[2]-box[0])*(box[3]-box[1])
                    vals.append(w*h/(a+b-w*h))
                rebuilt=max(vals,default=0.)
                original=r['iou'][i][j]
                assert (rebuilt>=.5)==(original>=.5)
                worst=max(abs(original-rebuilt),worst)
                assert not any(r['channels'][ch]['sign'][i][j]==1 and not valid for ch in CHANNELS)
                summary['frame_class_labels_and_iou_flags']+=1
                summary['actual_proposals']+=int(valid)
                summary['matching_proposals']+=int(rebuilt>=.5)
    return {'counts':summary,'max_abs_iou_difference':worst}


def example(row,ch,level,mode):
    for c,cat in enumerate(('chair','sofa','toilet')):
        sign,grade,gold,match=columns(row,ch,c)
        for q in QUESTIONS:
            records=candidates(sign,grade,level,q);known=possible(gold,q)
            ids=terrain(records)
            if mode=='unreachable':
                for mask in range(8):
                    a=on_mask(records,mask);status=judge(a,known,sign,gold,match)
                    if status not in ('supported','abstain') and all(judge(v,known,sign,gold,match) in ('supported','abstain') for v in ids):
                        return dict(category=cat,query=q,mask=mask,assumed_subset_witness=a,unreachable_status=status,
                                feasible_AB_ABC_proofs=ids,feasible_statuses=[judge(v,known,sign,gold,match) for v in ids])
            elif all(ids) and ids[0][0]==ids[1][0] and ids[0][1]!=ids[1][1]:
                return dict(category=cat,query=q,feasible_AB_ABC_proofs=ids,
                            feasible_statuses=[judge(v,known,sign,gold,match) for v in ids])
    return None


def full(reference_dir=None):
    import numpy as np
    import evaluate_routes as primary
    out=Counter()
    read=lambda p:[json.loads(s) for s in (HERE/(p+'_values.jsonl')).read_text().splitlines()]
    cal=read('calibration');test=read('test')
    assert len(cal)==378 and len(test)==379
    assert len(set(r['visit_id'] for r in cal+test))==757
    packets=json.loads((HERE/'calibration_packet.json').read_text())
    ref=json.loads((HERE/'results.json').read_text())
    ranks_,p,p_next=ranks(378,379)
    assert ranks_==ref['rank']
    all_groups={};switches={};differences={};cases={}
    for ch in CHANNELS:
        cal_m=[entrance(row,ch,out,primary) for row in cal]
        test_m=[entrance(row,ch,out,primary) for row in test]
        out['matched_visit_entrance_vectors']+=len(cal_m)+len(test_m)
        differences[ch]={part:{'all_subset_above_reachable':sum(v[2]>v[1] for v in mat),
            'inventory_above_reachable':sum(v[3]>v[1] for v in mat),'reachable_above_truth':sum(v[1]>v[0] for v in mat)}
            for part,mat in [('calibration',cal_m),('test',test_m)]}
        if ch=='context':
            level=packets['batch'][ch]['reachable']
            candidates_rows=[r for r,v in zip(test,test_m) if v[2]>level>=v[1]]
            cases['context_subset_only_violations_at_primary']=[example(r,ch,level,'unreachable') for r in candidates_rows]
            cases['context_first_witness_switch_at_primary']=next((e for r in test if (e:=example(r,ch,level,'switch'))),None)
        memo={}
        for kind,k in ranks_.items():
            for col,loss in enumerate(LOSSES):
                level=sorted(v[col] for v in cal_m)[k-1] if k<=len(cal) else 1001
                assert level==packets[kind][ch][loss]
                key='/'.join((kind,ch,loss)); entry=ref['controller'][key]
                assert entry['level']==level
                failures=[sum(v[i]>level for v in test_m) for i in range(4)]
                assert entry['visit_failures']==failures
                if level not in memo:
                    sums={s:Counter() for s in ('adaptive','full')}
                    queries={s:{q:Counter() for q in QUESTIONS} for s in sums};vec=[];sw=Counter()
                    for row in test:
                        totals,by,fam=deployed(row,ch,level);sw.update(fam)
                        vec.append(totals['adaptive']['supported'])
                        for s in sums:
                            sums[s].update(totals[s])
                            for q in QUESTIONS:queries[s][q].update(by[s][q])
                    memo[level]=(sums,queries,vec,sw)
                sums,queries,vec,sw=memo[level];switches[key]=dict(sw)
                all_groups[key]=np.array(vec)
                for s in sums:
                    assert sums[s]==Counter(entry[s]['total'])
                    for q in QUESTIONS:assert queries[s][q]==Counter(entry[s]['by_query'][q])
                out['matched_cutoffs']+=1;out['matched_family_counts']+=4;out['matched_schedule_tables']+=2
    bootstrap=np.random.default_rng(451722).integers(0,len(test),size=(10000,len(test)))
    for other in ('inventory','all_subsets','truth'):
        diff=(all_groups['batch/context/reachable']-all_groups['batch/context/'+other])/6
        value=[float(diff.mean()),*np.quantile(diff[bootstrap].mean(axis=1),[.025,.975])]
        np.testing.assert_allclose(value,ref['paired_context_service'][other],rtol=0,atol=1e-14)
    first=ref['controller']['batch/context/reachable']
    joint=(first['visit_failures'][1]<=18 and sum(all_groups['batch/context/reachable'])>=.10*2274
           and ref['paired_context_service']['inventory'][1]>0)
    assert bool(joint)==ref['joint_primary_pass']
    geometry=None
    if reference_dir is not None:
        reg=json.loads((HERE/'registry.json').read_bytes())
        vid={v['visit_id']:v['video_id'] for rows in (reg['calibration'],reg['test']) for v in rows}
        geometry=verify_geometry(reference_dir,cal+test,vid)
    return dict(counts=out,ranks=ranks_,entrance_score_differences=differences,nonidentifying_examples=cases,
                independent_source_overlap_check=geometry,exact_batch_failure_bound=p,one_looser_batch_failure_probability=p_next,
                primary_joint_pass=bool(joint),primary_threshold=first['level'],primary_totals=first['adaptive']['total'],
                primary_family_failures=first['visit_failures'],same_answer_different_witness=switches,
                hashes={name:sha256((HERE/name).read_bytes()).hexdigest() for name in
                        ('calibration_values.jsonl','test_values.jsonl','calibration_packet.json','results.json')})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');p.add_argument('--reference-dir',type=Path)
    args=p.parse_args()
    if args.full:
        print(json.dumps(full(args.reference_dir),sort_keys=True,indent=2))
    else:
        assert ranks(378,379)[0]=={'batch':369,'marginal':361}
        print('Exact ranks verified. Full mode requires a formally released test evaluation.')
