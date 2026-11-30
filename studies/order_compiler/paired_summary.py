"""Post-test visit-level paired uncertainty for the algebraically equivalent instructions."""
from pathlib import Path
import json
import numpy as np
from test_orders import HERE,ISSUE,writers,act,menus,truth,product
def evaluate():
    methods,_=writers();rows=[json.loads(s) for s in (ISSUE/'test_values.jsonl').read_text().splitlines()]
    families=list(menus());values=np.zeros((len(rows),len(families),3),int)
    for i,r in enumerate(rows):
        model=r['channels']['context']
        for c in range(3):
            sign=tuple(s[c] if g[c]>=950 else -1 for s,g in zip(model['sign'],model['grade']))
            gold=[a[c] for a in r['gold']]
            for j,f in enumerate(families):
                expr=menus()[f][1];metrics=[]
                for alg in ('compiled','syntax'):
                    cost,(v,src)=act(methods[f,1,alg],sign)
                    ok=v is not None and all(sign[t]==gold[t] and (sign[t]==0 or r['iou'][t][c]>=.5) for t in src) and all(truth(expr,w)==v for w in product(*[([0,1] if g<0 else [g]) for g in gold]))
                    metrics.append((cost==3,ok,v is not None and not ok))
                values[i,j]+=np.asarray(metrics[0],int)-np.asarray(metrics[1],int)
    rng=np.random.default_rng(464310);draws=rng.integers(len(rows),size=(20000,len(rows)))
    def report(mat,den):
        rate=mat.sum(0)/den;boot=mat[draws].sum(1)/den
        return dict(count=mat.sum(0).tolist(),denominator=den,rate=rate.tolist(),paired_visit_bootstrap_95=np.quantile(boot,[.025,.975],axis=0).tolist())
    out={f:report(values[:,j],len(rows)*3) for j,f in enumerate(families)}
    out['all']=report(values.sum(1),len(rows)*9)
    out['columns']=['extra_C_purchases','extra_supported','extra_unsupported']
    out['uncertainty']='Post-test descriptive paired visit bootstrap; 20,000 draws; three classes and all equivalent formulations remain together.'
    return out
if __name__=='__main__':
    (HERE/'paired_summary.json').write_text(json.dumps(evaluate(),indent=2)+'\n')
