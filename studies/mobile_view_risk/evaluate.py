"""Frozen evaluation of three actually sampled RGB frames per ARKitScenes visit.

Standalone stdlib; no imagery, weights, Apple geometry or network access. Input is JSONL.
Run --self-test without data; run on the official manifest only after the registration is released.
"""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import gzip
from itertools import product
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'provenance_risk'))
from risk import group_entrance,cut_level

CLASSES=('chair','sofa','toilet')
ORDERS={'earliest':(0,1,2),'latest':(2,1,0)}
QUERIES=tuple(product(CLASSES,ORDERS))
LEVELS=range(102)
STATUSES=('supported','true_unsupported','wrong','indeterminate_truth','abstain')
METHODS=('naive','truth_only','provenance','raw_joint')
SCHEDULES=('priority_stop','chronological_stop','force_three')
GOLD={'positive':1,'negative':0,'indeterminate':-1}

def is_probability(x):
    return isinstance(x,(float,int)) and not isinstance(x,bool) and math.isfinite(x) and 0<=x<=1

def valid_box(box):
    return (isinstance(box,(list,tuple)) and len(box)==4 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in box)
            and box[0]<box[2] and box[1]<box[3])

def read_rows(path):
    raw=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [validate(x) for x in raw]

def validate(row):
    assert row['visit_id'] is not None and row['split'] in ('development','calibration','evaluation')
    assert len(row['frames'])==3
    for frame in row['frames']:
        assert 'frame_id' in frame
        for c in CLASSES:
            s=frame['score'][c];io=frame['witness_iou'][c]
            assert s is None or is_probability(s)
            assert io is None or is_probability(io)
            assert frame['gold'][c] in GOLD
    return row

def raw_sign(frame,c,j):
    if j==101:return -1
    s=frame['score'][c];box=frame['box'][c]
    if s is None or (box is not None and not valid_box(box)) or (box is None and s!=0):return -1
    predicted=int(s>=.5)
    evidence=s if predicted else (1-s)/2
    return predicted if evidence>=j/100 else -1

@lru_cache(None)
def explicit_answer(states,order,mask):
    for i in order:
        if not (mask>>i)&1 or states[i]==-1:return None
        if states[i]==1:return i
    return 3 # none among the three sampled timestamps

@lru_cache(None)
def truth_options(gold,order):
    choices=[(0,1) if x==-1 else (x,) for x in gold]
    return frozenset(explicit_answer(tuple(w),order,7) for w in product(*choices))

def sign_grounded(frame,c,sign):
    g=GOLD[frame['gold'][c]]
    if g==-1:return None
    if sign!=g:return False
    if not sign:return True
    iou=frame['witness_iou'][c]
    return None if iou is None else iou>=.50

def proof_fields(order,a):
    return order if a==3 else order[:order.index(a)+1]

def assess(frames,c,order,states,mask,a,possible):
    if a is None:
        return ('abstain',False,False,False,False)
    truth=True if possible=={a} else False if a not in possible else None
    grounds=[sign_grounded(frames[i],c,states[i]) if mask>>i&1 else False for i in proof_fields(order,a)]
    proof=False if any(x is False for x in grounds) else None if any(x is None for x in grounds) else True
    outcome=('wrong' if truth is False else 'indeterminate_truth' if truth is None else
             'supported' if proof is True else 'true_unsupported')
    return (outcome,truth is not True,truth is not True or proof is not True,
            truth is False or proof is False,truth is None or proof is None)

def query_state(frames,c,order,j):
    states=tuple(raw_sign(f,c,j) for f in frames)
    gold=tuple(GOLD[f['gold'][c]] for f in frames)
    return states,truth_options(gold,order)

def family(frames,j):
    terr=perr=rerr=definite=indeterminate=False
    for c in CLASSES:
        states=tuple(raw_sign(f,c,j) for f in frames)
        rerr|=any(v!=-1 and sign_grounded(f,c,v) is not True for f,v in zip(frames,states))
        for order in ORDERS.values():
            possibles=truth_options(tuple(GOLD[f['gold'][c]] for f in frames),order)
            for mask in range(8):
                a=explicit_answer(states,order,mask)
                _,t,p,d,u=assess(frames,c,order,states,mask,a,possibles)
                terr|=t;perr|=p;definite|=d;indeterminate|=u
    # In this logic every necessary premise refers to the actual selected box and a bought frame.
    if perr and not rerr:raise AssertionError('Raw audit failed to cover the proof premises')
    assert not terr or perr
    return tuple(map(bool,(terr,perr,rerr,definite,indeterminate)))

def choose(frames,c,order,j,schedule):
    states,possible=query_state(frames,c,order,j)
    if j==101 and schedule!='force_three':
        return 0,None,assess(frames,c,order,states,0,None,possible)
    route=order if schedule=='priority_stop' else (0,1,2)
    mask=0
    for i in route:
        mask|=1<<i
        if schedule=='force_three':continue
        if explicit_answer(states,order,mask) is not None:break
        # Is any future certificate still possible without buying an acquired unknown frame again?
        for k in order:
            if not mask>>k&1:break
            if states[k]<0:
                return mask,None,assess(frames,c,order,states,mask,None,possible)
    a=explicit_answer(states,order,mask)
    return mask,a,assess(frames,c,order,states,mask,a,possible)

def new_stats():
    return Counter({key:0 for key in (*STATUSES,'cases','frames','published','positive_published','none_published',
                                       'definite_errors','indeterminate_truth_or_witness')})

def update(st,mask,a,audit):
    st[audit[0]]+=1;st['cases']+=1;st['frames']+=mask.bit_count()
    st['published']+=a is not None
    st['positive_published']+=a is not None and a!=3
    st['none_published']+=a==3
    st['definite_errors']+=audit[3]
    st['indeterminate_truth_or_witness']+=audit[4]

def summarize(st):
    out=dict(st)
    n=st['cases']
    out.update(supported_share=st['supported']/n,mean_frames=st['frames']/n,
               issued_share=st['published']/n,
               unlicensed_given_published=((st['published']-st['supported'])/st['published'] if st['published'] else None))
    assert sum(st[x] for x in STATUSES)==n
    return out

def run(data,require_registered=True):
    cal=[r for r in data if r['split']=='calibration']
    test=[r for r in data if r['split']=='evaluation']
    assert len({str(r['visit_id']) for r in data})==len(data)
    if require_registered:assert len(cal)==len(test)==91
    curves={str(r['visit_id']):[family(r['frames'],j) for j in LEVELS] for r in (*cal,*test)}
    scores={k:[group_entrance([e[i] for e in curve]) for i in range(3)] for k,curve in curves.items()}
    reference={}
    for label,split in [('calibration',cal),('evaluation',test)]:
        ref={c:dict(Counter(f['gold'][c] for r in split for f in r['frames'])) for c in CLASSES}
        missing={c:sum(f['score'][c] is None for r in split for f in r['frames']) for c in CLASSES}
        reference[label]={'class_status_counts':ref,'missing_detector_inputs':missing,
                          'all_scores_missing_visits':sum(all(f['score'][c] is None for f in r['frames'] for c in CLASSES) for r in split)}
    out={'calibration_visits':len(cal),'evaluation_visits':len(test),'reference':reference,'runs':{},'paired':{}}
    decisions=[]
    for alpha in (.05,.10,.20):
        cuts=[0]+[cut_level([scores[str(r['visit_id'])][i] for r in cal],alpha,101) for i in range(3)]
        out['runs'][str(alpha)]={}
        for method,j in zip(METHODS,cuts):
            tests=[curves[str(r['visit_id'])][j] for r in test]
            result={'cut_level':j,'family_t_p_r_definite_indeterminate_counts':list(map(sum,zip(*tests))),
                    'schedules':{}}
            for sch in SCHEDULES:
                total=new_stats();byq={c+'/'+t:new_stats() for c,t in QUERIES}
                any_bad=any_wrong=0
                for r in test:
                    b=t=False
                    for c,label in QUERIES:
                        order=ORDERS[label]
                        mask,a,aud=choose(r['frames'],c,order,j,sch)
                        if sch!='force_three':
                            assert a==choose(r['frames'],c,order,j,'force_three')[1]
                        update(total,mask,a,aud);update(byq[c+'/'+label],mask,a,aud)
                        b|=aud[2];t|=aud[1]
                        if alpha==.05:
                            decisions.append({'visit_id':r['visit_id'],'query':c+'/'+label,'method':method,
                                'schedule':sch,'level':j,'mask':mask,'frames':mask.bit_count(),'answer':a,
                                'outcome':aud[0],'truth_unverified':aud[1],'proof_unverified':aud[2],
                                'definite_error':aud[3],'indeterminate':aud[4]})
                    any_bad+=b;any_wrong+=t
                result['schedules'][sch]={'total':summarize(total),'by_query':{k:summarize(s) for k,s in byq.items()},
                    'visits_any_unlicensed':any_bad,'visits_any_unverified_truth':any_wrong}
            out['runs'][str(alpha)][method]=result
        for sch in SCHEDULES:
            nominal=out['runs'][str(alpha)]['provenance']['schedules'][sch]['total']
            for m in ('naive','truth_only','raw_joint'):
                ref=out['runs'][str(alpha)][m]['schedules'][sch]['total']
                out['paired'][f'{alpha}/{sch}/provenance_minus_{m}']={k:nominal[k]-ref[k] for k in ('supported','published','frames','true_unsupported','wrong','indeterminate_truth')}
    return out,decisions,scores

def self_test():
    n=0
    for states in product((-1,0,1),repeat=3):
        frames=[]
        for i,s in enumerate(states):
            score=None if s==-1 else .99 if s else 0.
            frames.append(dict(frame_id=i,score={c:score for c in CLASSES},
                box={c:([0.,0.,1.,1.] if s==1 else None) for c in CLASSES},gold={c:'positive' if s==1 else 'negative' if s==0 else 'indeterminate' for c in CLASSES},
                witness_iou={c:1. if s==1 else 0. for c in CLASSES}))
        for order in ORDERS.values():
            for j in (0,40,60,101):
                full=choose(frames,'chair',order,j,'force_three')
                for sch in SCHEDULES[:-1]:assert choose(frames,'chair',order,j,sch)[1]==full[1]
                n+=1
        for j in (0,40,60,101):assert not any(family(frames,j)[:3])
    assert n==216
    return n

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('records',nargs='?')
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:print('synthetic schedule checks',self_test())
    if a.records:
        dataset=read_rows(a.records);output,traces,scores=run(dataset)
        output['input_sha256']=sha256(Path(a.records).read_bytes()).hexdigest()
        a.out.mkdir(exist_ok=True,parents=True)
        (a.out/'evaluation.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
        (a.out/'visit_scores.json').write_text(json.dumps(scores,indent=2)+'\n')
        with (a.out/'decisions.jsonl.gz').open('wb') as of:
            with gzip.GzipFile(filename='',fileobj=of,mode='wb',mtime=0) as gz:
                for t in traces:gz.write((json.dumps(t,separators=(',',':'),allow_nan=False)+'\n').encode())
