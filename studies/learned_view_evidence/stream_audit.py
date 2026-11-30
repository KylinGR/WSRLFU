"""Literal subset enumeration and disclosure-limited action replay, independent of the primary evaluation."""
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import ceil
import argparse,gzip,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ORDERS=((0,1,2),(2,1,0))
CATS=('chair','sofa','toilet')
def infer(paid,order):
    for j in order:
        if j not in paid or paid[j]<0:return None
        if paid[j]:return j
    return 3
@lru_cache(None)
def true_orders(labels,order):
    return {next((i for i in order if complete[i]),3) for complete in product(*[(0,1) if x==-1 else (x,) for x in labels])}
def errors(row,channel,level):
    d=row['channels'][channel];truth=proof=raw=False
    for c in range(3):
        labels=tuple(f[c] for f in row['gold'])
        sg={j:s[c] for j,(s,g) in enumerate(zip(d['sign'],d['grade'])) if s[c]>=0 and g[c]>=level}
        fails={j for j,s in sg.items() if s!=labels[j] or (s==1 and row['iou'][j][c]<.5)}
        raw|=bool(fails)
        for order in ORDERS:
            possible=true_orders(labels,order)
            for mask in range(8):
                opened={j:s for j,s in sg.items() if mask&(1<<j)}
                answer=infer(opened,order)
                if answer is None:continue
                necessary=order if answer==3 else order[:1+order.index(answer)]
                t=(possible!={answer})
                truth|=t;proof|=t or bool(fails.intersection(necessary))
    return (int(truth),int(proof),int(raw))
def direct_entrance(r,channel):
    cutoffs=sorted({0,*(g for fs in r['channels'][channel]['grade'] for g in fs if g>=0)})
    output=[0,0,0]
    for level in cutoffs:
        for k,v in enumerate(errors(r,channel,level)):
            if v:output[k]=level+1
    return output
class Purchaser:
    def __init__(self,record,level,cat):
        self.__hidden=record;self.level=level;self.cat=cat;self.paid={}
    def open(self,j):
        if j in self.paid:raise RuntimeError('Frame read twice')
        g=self.__hidden['grade'][j][self.cat];s=self.__hidden['sign'][j][self.cat]
        self.paid[j]=s if g>=self.level else -1
        return self.paid[j]
def stream(ref,channel,level,cat,order):
    sensor=Purchaser(ref['channels'][channel],level,cat)
    if level==1001:return [],[],None
    for j in order:
        s=sensor.open(j)
        if s<0:return list(sensor.paid),list(sensor.paid.values()),None
        if s>0:return list(sensor.paid),list(sensor.paid.values()),j
    return list(sensor.paid),list(sensor.paid.values()),3
def audit():
    cal=list(map(json.loads,(HERE/'calibration_values.jsonl').read_text().splitlines()));test=list(map(json.loads,(HERE/'test_values.jsonl').read_text().splitlines()))
    source={r['visit_id']:r for r in test};settings=json.loads((HERE/'cutoffs.json').read_text())
    report={'cutoffs_verified':0,'test_family_counts_verified':0,'live_trace_decisions_verified':0,'calibration_visits':len(cal),'test_visits':len(test)}
    result=json.loads((HERE/'results.json').read_text())
    for ch in settings:
        tr=[direct_entrance(r,ch) for r in cal];te=[direct_entrance(r,ch) for r in test]
        for alpha in (.05,.1,.2):
            rank=ceil((len(tr)+1)*(1-Fraction(str(alpha))))
            for k,risk in enumerate(('truth','provenance','atomic')):
                cut=sorted(v[k] for v in tr)[rank-1]
                assert cut==settings[ch][str(alpha)][risk];report['cutoffs_verified']+=1
                observed=[sum(v[i]>cut for v in te) for i in range(3)]
                expected=result['methods'][ch][str(alpha)][risk]['family_fail_truth_provenance_atomic']
                assert observed==expected;report['test_family_counts_verified']+=3
    status=Counter();field=Counter()
    with gzip.open(HERE/'traces.jsonl.gz','rt') as f:
        for line in f:
            trace=json.loads(line);row=source[trace['visit']];chan=trace['channel'];c=CATS.index(trace['category'])
            j=settings[chan]['0.05'][trace['risk']]
            o=ORDERS[0 if trace['order']=='earliest' else 1]
            bought,signs,a=stream(row,chan,j,c,o)
            assert (bought,signs,a)==(trace['path'],trace['sign'],trace['answer'])
            report['live_trace_decisions_verified']+=1
            if chan=='context' and trace['risk']=='provenance':
                bucket=(trace['outcome'],len(bought),'none' if a==3 else ('abstain' if a is None else 'named'))
                status[bucket]+=1;field[','.join(map(str,bought))]+=1
    report['primary_purchase_enumeration']=[dict(outcome=s,reads=n,answer_type=a,cases=count) for (s,n,a),count in sorted(status.items())]
    report['primary_paid_paths']=dict(field)
    return report
if __name__=='__main__':print(json.dumps(audit(),indent=2,sort_keys=True))
