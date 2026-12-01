from itertools import combinations
import json
import sys
import numpy as np
from run import HERE,CONDITIONS,POINTS,Branches,SequenceGame,INDEX,get,put,digest,mix,thaw


def fit():
    f=get('frozen.json');results={}
    for regime,rec in f.items():
        C=np.array(rec['fit_cost_by_plan_by_shift'])[:,:4]
        regrets=C-C.min(axis=0)
        values={}
        for k in range(1,5):
            best=None
            for ids in combinations(range(len(C)),k):
                prob,v=mix(regrets[list(ids)])
                if best is None or v<best['fit']-1e-9:
                    best={'fit':v,'ids':ids,'probabilities':prob.tolist()}
            values[str(k)]=best
        results[regime]=values
    put('blind_menu_frozen.json',{'source_sha256':digest('frozen.json'),'conditions':results})


def score():
    source=get('frozen.json');f=get('blind_menu_frozen.json')
    assert f['source_sha256']==digest('frozen.json')
    physical=Branches('test');ans={}
    for service,fee in CONDITIONS:
        regime=f'{service}/{fee}'
        g=SequenceGame(physical,service,fee);base=source[regime]
        plans=np.vstack([thaw(g,row) for row in base['plans']])
        cs=plans@g.total[:7,INDEX['loss']].T
        oracle=(np.asarray(base['methods']['model_informed'])[:7]*cs.T).sum(axis=1)
        vals={}
        for k,rec in f['conditions'][regime].items():
            loss=np.array(rec['probabilities'])@cs[rec['ids']]
            vals[k]={'fit':rec['fit'],'heldout_worst_excess':float(max(loss-oracle)),
                     'heldout_worst_cost':float(max(loss)),'heldout_excess':(loss-oracle).tolist()}
        ans[regime]=vals
    put('blind_menu_results.json',{'source_sha256':digest('blind_menu_frozen.json'),'conditions':ans})


if __name__=='__main__':{'fit':fit,'test':score}[sys.argv[1]]()
