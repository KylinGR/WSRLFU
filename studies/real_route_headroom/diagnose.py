"""Which recorded views, camera readings and purchases could establish the assigned report?"""
import json,sys
from pathlib import Path
from collections import Counter,defaultdict
from itertools import permutations
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'active_vision_patrol'))
from planner import Planner,ORDERS,POLICIES
KEYS='LRM'
PATHS=('', 'L','R','M','LR','RL','LM','RM','LRM','RLM')
BINS=('reference_insufficient','detector_insufficient','missed_purchase','unused_proof','supported')
def load(name):return json.loads((HERE/'inputs'/(name+'.json')).read_bytes())
def write(name,x):(HERE/(name+'.json')).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def proofs(q,syms,views):
    """Return all allowable certificates for the order based only on offered view tokens."""
    ss={k:syms[KEYS.index(k)] for k in views}
    if q=='exists':
        pos=[(k,) for k in KEYS if ss.get(k)=='P']
        if pos:return pos
        return [tuple(KEYS)] if all(ss.get(k)=='N' for k in KEYS) else []
    need=[]
    for k in ORDERS[q]:
        if ss.get(k) not in ('N','P'):return []
        need.append(k)
        if ss[k]=='P':break
    return [tuple(need)]
def eligible(q,row,mode,path):
    if mode=='reference':return bool(proofs(q,row['reference'],path))
    return any(all(row['qualified'][KEYS.index(k)] for k in proof) for proof in proofs(q,row['token'],path))
def viewsets(q,row,mode,menu=PATHS):
    return [p for p in menu if eligible(q,row,mode,p)]
def original(chooser,q,row):
    h={};order=[]
    while True:
        a=chooser(h)
        if a in ('submit','defer'):break
        assert a in KEYS and a not in h and 'M' not in h
        order.append(a);h[a]=row['token'][KEYS.index(a)]
    path=''.join(order)
    if a=='defer':status='defer'
    else:status='supported' if eligible(q,row,'detector',path) else 'unsupported'
    return path,status
def diagnose(data,fit):
    jobs=data['test'];model=Planner(fit);mean=defaultdict(list)
    bins=defaultdict(Counter);sets={};paths={};pair=Counter();home=defaultdict(Counter);reason=Counter();sem=defaultdict(Counter);price={};grades=defaultdict(Counter);positive=Counter()
    flags=defaultdict(list);ind=defaultdict(list)
    for i,row in enumerate(jobs):
        local=Counter()
        for q in [*ORDERS,'exists']:
            rr=viewsets(q,row,'reference');dd=viewsets(q,row,'detector');assert set(dd)<=set(rr)
            sets[i,q]=(rr,dd)
            for m,arr in [('reference',rr),('detector',dd)]:
                c=sem[q+'_'+m];c['jobs']+=1;c['all']+=bool(arr);c['origin_only']+=any('M' not in v for v in arr);c['move_immediately']+=('M' in arr);c['needs_destination']+=bool(arr) and all('M' in z for z in arr);c['needs_a_side_before_departure']+=bool(arr) and all(any(k in z for k in 'LR') for z in arr)
                for n in (1,2,3):c[f'reads_at_most_{n}']+=any(len(v)<=n for v in arr)
            if q=='exists':continue
            if rr and not dd:
                target=proofs(q,row['reference'],KEYS)[0]
                bad=next(k for k in target if not row['qualified'][KEYS.index(k)])
                g,t=(row[k][KEYS.index(bad)] for k in ('reference','token'))
                reason['ambiguous' if t=='U' else 'wrong_sign' if g!=t else 'positive_box_below_iou']+=1
            if rr:
                cert=proofs(q,row['reference'],KEYS)[0]
                positive['named_positive' if row['reference'][KEYS.index(cert[-1])]=='P' else 'all_negative']+=1
                if dd:positive['detectable_named_positive' if row['reference'][KEYS.index(cert[-1])]=='P' else 'detectable_all_negative']+=1
            for p in POLICIES:
                hist,status=original(model.actor(q,row['front'],row['meters'],p),q,row);paths[i,q,p]=(hist,status)
                b=('reference_insufficient' if not rr else 'detector_insufficient' if not dd else 'missed_purchase' if hist not in dd else 'unused_proof' if status!='supported' else 'supported')
                assert (b=='supported')==(status=='supported')
                bins[p][b]+=1;grades[p][status]+=1
                if p=='contingent':
                    local[b]+=1;local[status+'_decision']+=1
                    home[row['home']][b]+=1;home[row['home']][status+'_decision']+=1
                    if dd and status!='supported':
                        home[row['home']]['forgone_despite_valid_detector']+=1
        for side in ('left','right'):
            qa,qb='local_'+side,'away_'+side
            a,sa=paths[i,qa,'contingent'];b,sb=paths[i,qb,'contingent']
            if ('M' in a)==('M' in b):continue
            pair['endpoint_switches']+=1
            for im,m in enumerate(('reference','detector')):
                x,y=sets[i,qa][im],sets[i,qb][im]
                pair[m+'_both_possible_any_path']+=bool(x and y)
                pair[m+'_both_possible_given_chosen_endpoints']+=any(('M' in z)==('M' in a) for z in x) and any(('M' in z)==('M' in b) for z in y)
                pair[m+'_both_possible_using_purchased_fields']+=(a in x and b in y)
            pair['both_actually_issued_supported']+=(sa==sb=='supported')
        for k in (*BINS,'supported_decision','unsupported_decision','defer_decision'):flags[k].append(local[k])
    records=sorted(set(r['record'] for r in jobs));rng=np.random.default_rng(149450119);mult=np.zeros((20000,len(records)),int)
    for h in sorted(set(r['home'] for r in jobs)):
        ix=[l for l in records if any(r['record']==l and r['home']==h for r in jobs)]
        drawn=rng.choice(ix,(len(mult),len(ix)),replace=True)
        for l in ix:mult[:,l]=(drawn==l).sum(axis=1)
    rows=lambda v:np.bincount([r['record'] for r in jobs],weights=v,minlength=len(records))
    base=np.full(len(jobs),4)
    rates={}
    fr=lambda k:np.asarray(flags[k]);sup=fr('supported')
    g=base-fr(BINS[0]);d=g-fr(BINS[1]);t=sup+fr('unsupported_decision')
    def ratio(name,a,b):
        aa,bb=rows(a),rows(b);den=mult@bb;boot=(mult@aa)[den>0]/den[den>0]
        rates[name]=dict(n=int(sum(a)),d=int(sum(b)),fraction=float(sum(a)/sum(b)),within_home_recording_interval_95=np.quantile(boot,[.025,.975]).tolist())
    for k in BINS:ratio(k,fr(k),base)
    ratio('reference_solvable',g,base);ratio('detector_given_reference',d,g);ratio('supported_given_detector',sup,d);ratio('supported_given_issued',sup,t);ratio('unsupported_given_issued',t-sup,t)
    output={'registered_jobs':len(jobs)*len(ORDERS),'all_policies':{p:{'partition':{k:bins[p][k] for k in BINS},'issued':dict(grades[p]),'conditional_support_among_issued':grades[p]['supported']/(grades[p]['supported']+grades[p]['unsupported'])} for p in POLICIES},'matched_endpoint_pairs':dict(pair),'fitted_controller_rates':rates,'fitted_per_home':{str(k):dict(v) for k,v in home.items()},'first_detector_gap_cause':dict(reason),'reference_proof_polarity':dict(positive),'eligibility_by_work_order':dict(sem)}
    return output,sets
if __name__=='__main__':
    out,_=diagnose(load('action_statistics'),load('fit'));write('diagnosis',out)
    print(out['all_policies']['contingent'],out['matched_endpoint_pairs'],out['first_detector_gap_cause'])
