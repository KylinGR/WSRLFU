"""Independent direct evaluation of all deployed three-floor policies, including failed service."""
from collections import defaultdict
from pathlib import Path
import hashlib,json
import numpy as np
P=Path(__file__).resolve().parent;T=P.parents[1]/'priority_patrol'
read=lambda f:json.loads(f.read_bytes())
ORD=[(1,2,3),(3,2,1)]
def report(word,order):return next((f for f in order if word >> (2*f-2)&3),0)
def record(row,order,word):
    bits=[-1]*6
    for r in row['receipts']:
        for j,y in enumerate(r['bits']):
            if y in (0,1):bits[2*r['floor']-2+j]=y
    labels={report(w,order) for w in range(64) if all(b==-1 or ((w>>j)&1)==b for j,b in enumerate(bits))}
    answered=len(labels)==1;right=answered and labels=={report(word,order)}
    return (row['seconds']+120*(not row['service']),row['seconds']+120*(not (row['service'] and right)),answered,bits)

def main():
    for f in ('protocol.sha256','implementation.sha256','live_protocol.sha256'):
        for line in (P/f).read_text().splitlines():
            d,n=line.split(maxsplit=1);assert hashlib.sha256((P/n).read_bytes()).hexdigest()==d
    policies=read(P/'policies.json');res=read(P/'results.json');fit=read(P/'fit.json')
    test=[read(f) for f in sorted((T/'test_raw').glob('*.json'))];assert len(test)==320
    cal=[read(f) for f in sorted((P/'fit_raw').glob('*.json'))]
    assert len(cal)==60 and not {r['config']['seed'] for r in cal}&{r['config']['seed'] for r in test}
    errors=[];paths=0;analytical=[]
    for cell,(d,order) in enumerate([(d,o) for d in ('up','down') for o in ORD]):
        ori=1 if d=='up' else 3;config=fit['cost'][d]
        bill=lambda r:r['seconds']+120*(not r['service'])
        def difference(a):
            return np.mean([bill(x['rows'][d+'_'+a])-bill(x['rows'][d+'_pass']) for x in cal])
        assert abs(difference('early')-config['a'])<1e-9 and abs(difference('return')-config['b'])<1e-9
        f_need=1. if ori==order[0] else 1/16
        pred={'D':.25*f_need*min(120.,config['b']),'A':config['a']}
        ref=res['references'][str(cell)]
        assert max(abs(pred[k]-ref['model_q'][k]) for k in pred)<1e-9
        analytical.append(pred);pr=[]
        for doc in test:
            w=doc['config']['world'];rows=doc['rows']
            early,passed,ret=(rows[d+'_'+a] for a in ('early','pass','return'))
            e=record(early,order,w);p=record(passed,order,w);r=record(ret,order,w)
            reached=next(v for v in passed['events'] if v['event']=='dispatch')['ok']
            b=p[3];take=[b[2*(f-1)+j] for f in ((2,3) if d=='up' else (2,1)) for j in range(2)]
            o=str(sum(y*2**i for i,y in enumerate(take))) if -1 not in take else 'missing'
            pr.append((e,p,r,reached,o))
        for pp in [v for v in policies if v['cell']==cell]:
            total=0.
            for e,p,r,reached,o in pr:
                if pp['action']=='A':total+=.75*e[0]+.25*e[1]
                else:
                    ret=reached and not p[2] and pp['late'].get(o,'B')=='B'
                    total+=.75*p[0]+.25*(r[1] if ret else p[1])
                paths+=2
            errors.append(abs(total/len(test)-pp['test_loss']))
    assert max(errors)<1e-8
    out=dict(policies=len(policies),native_layout_order_outcomes=paths,calibration_paths=360,full_model_root_prices=analytical,
             maximum_absolute_native_loss_error=max(errors))
    (P/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
