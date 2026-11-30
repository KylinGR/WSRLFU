"""Aggregate all 0..1001 thresholds from exact grade bands, using sanitized receipts."""
from collections import Counter
from itertools import accumulate
from pathlib import Path
import argparse,json
import audit_routes as audit

HERE=Path(__file__).resolve().parent
COUNTS=('supported','true_unsupported','wrong','indeterminate','abstain','reads','early_supported','supported_positive')
ALLOWED=range(1002)


def aggregate():
    data={}
    for part in ('calibration','test'):
        rows=[json.loads(l) for l in (HERE/(part+'_values.jsonl')).read_text().splitlines()]
        data[part]={}
        for ch in audit.CHANNELS:
            # For each aggregate retain the first grade at which its value changes.
            delta={key:[0]*1003 for key in ('family/'+n for n in audit.LOSSES)}
            for s in ('adaptive','full'):
                for key in COUNTS:delta[s+'/'+key]=[0]*1003
            for r in rows:
                # A policy can additionally stop at 1001 even when all source signs are unavailable.
                breaks=sorted({g for f in r['channels'][ch]['grade'] for g in f if g>=0}|{1000,1001})
                lower=0
                for upper in breaks:
                    bad=[False]*4
                    for c in range(3):
                        sign,grade,gold,match=audit.columns(r,ch,c)
                        for q in audit.QUESTIONS:
                            known=audit.possible(gold,q)
                            candidates=audit.candidates(sign,grade,upper,q)
                            for mask in range(8):
                                a=audit.on_mask(candidates,mask)
                                status=audit.judge(a,known,sign,gold,match)
                                if status in ('supported','abstain'):continue
                                bad[2]=True
                                if mask in audit.ROUTES:
                                    bad[1]=True
                                    if status!='true_unsupported':bad[0]=True
                        bad[3]|=any(s>=0 and g>=upper and (s!=ref or (s==1 and not m))
                                    for s,g,ref,m in zip(sign,grade,gold,match))
                    summ,_,_=audit.deployed(r,ch,upper)
                    values={'family/'+name:int(b) for name,b in zip(audit.LOSSES,bad)}
                    for mode,t in summ.items():
                        for key in COUNTS:values[mode+'/'+key]=t[key]
                    for key,num in values.items():
                        delta[key][lower]+=num
                        delta[key][upper+1]-=num
                    lower=upper+1
            counts={k:list(accumulate(v))[:1002] for k,v in delta.items()}
            for mode in ('adaptive','full'):
                assert all(sum(counts[mode+'/'+k][j] for k in COUNTS[:5])==len(rows)*6 for j in ALLOWED)
            data[part][ch]={k:[[j,v[j]] for j in ALLOWED if j==0 or v[j]!=v[j-1]] for k,v in counts.items()}
    return {'encoding':'Each pair is [first inclusive grade, count]. Carry forward to next change; 1001 is forced withholding.',
            'within_level_family':'Family failures at exactly the displayed grade; calibration uses the last violating grade plus one.',
            'counts':data}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args()
    args.output.write_text(json.dumps(aggregate(),sort_keys=True,separators=(',',':'))+'\n')
