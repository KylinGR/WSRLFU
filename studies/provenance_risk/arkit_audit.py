"""Independent full-prefix/lifetime reconstruction of the three-frame ARKit route score."""
from fractions import Fraction
from math import ceil
from itertools import product
from pathlib import Path
import argparse
import json
import math

CATS=('chair','sofa','toilet')
def row_scores(row):
    out=[0,0,0]
    frames=row['frames']
    for c in CATS:
        labels=[];correct=[];lives=[]
        for f in frames:
            s=f['score'][c];box=f['box'][c]
            usable=(s is not None and ((box is None and s==0) or (box is not None and len(box)==4
                and all(isinstance(z,(int,float)) and math.isfinite(z) for z in box)
                and box[2]>box[0] and box[3]>box[1])))
            if not usable:
                labels.append(None);lives.append(-1);correct.append(None)
                continue
            positive=s>=.5
            strength=s if positive else (1-s)*.5
            life=max(j for j in range(101) if j/100<=strength)
            gold=f['gold'][c];iou=f['witness_iou'][c]
            ok=(gold==('positive' if positive else 'negative') and
                (not positive or (iou is not None and iou>=.5)))
            labels.append(positive);lives.append(life);correct.append(ok)
            if not ok:out[2]=max(out[2],life+1)
        gold=[f['gold'][c] for f in frames]
        for order in ((0,1,2),(2,1,0)):
            target=3;prefix=[]
            for i in order:
                if labels[i] is None:
                    target=None;break
                prefix.append(i)
                if labels[i]:
                    target=i;break
            if target is None:continue
            truth_set={next((i for i in order if w[i]),3)
                       for w in product(*[(False,True) if g=='indeterminate' else (g=='positive',) for g in gold])}
            life=1+min(lives[i] for i in prefix)
            if truth_set!={target}:out[0]=max(out[0],life)
            if truth_set!={target} or not all(correct[i] for i in prefix):
                out[1]=max(out[1],life)
    assert out[0]<=out[1]<=out[2]
    return out

def audit(records,output):
    rows=[json.loads(l) for l in Path(records).read_text().splitlines() if l.strip()]
    scores={str(d['visit_id']):row_scores(d) for d in rows if d['split']!='development'}
    original=json.loads((output/'visit_scores.json').read_text())
    assert scores==original
    ev=json.loads((output/'evaluation.json').read_text())
    cal=[scores[str(d['visit_id'])] for d in rows if d['split']=='calibration']
    test=[scores[str(d['visit_id'])] for d in rows if d['split']=='evaluation']
    assert len(cal)==len(test)==91
    matched=0
    for alpha,block in ev['runs'].items():
        k=ceil((len(cal)+1)*(1-Fraction(alpha)))
        for i,m in enumerate(('truth_only','provenance','raw_joint')):
            threshold=sorted(a[i] for a in cal)[k-1] if k<=len(cal) else 101
            assert threshold==block[m]['cut_level']
            original_counts=block[m]['family_t_p_r_definite_indeterminate_counts'][:3]
            assert [sum(s[j]>threshold for s in test) for j in range(3)]==original_counts
            matched+=3
    return {'visits':len(scores),'matched_entrance_scores':3*len(scores),'matched_heldout_family_counts':matched,
            'calculation':'Only maximal full-priority prefixes; no subset or history loops.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('records',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=audit(args.records,args.output)
    (args.output/'prefix_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
