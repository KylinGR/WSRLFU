"""Exact two-site latency counterexample, with exhaustive contingent single-job choices."""
from itertools import product
from functools import lru_cache
import json
from pathlib import Path
def solve(late_latency):
    fee=.25
    @lru_cache(None)
    def site(cache,j,left):
        known=cache[j]>=0
        risks={'guess0':8*(int(cache[j]!=0) if known else .5),
               'guess1':8*(int(cache[j]!=1) if known else .5),'omit':8}
        if not known and late_latency<=left:
            risks['read']=fee+.5*sum(site(tuple(bit if k==j else v for k,v in enumerate(cache)),j,left-late_latency)[0] for bit in (0,1))
        a=min(risks,key=risks.get);return risks[a],a
    @lru_cache(None)
    def dock(cache):
        q={'leave':.5*sum(site(cache,j,2)[0] for j in (0,1)),'backup':3.}
        for j in (0,1):
            if cache[j]==-1:q['read'+str(j)]=fee+.5*sum(dock(tuple(bit if k==j else v for k,v in enumerate(cache)))[0] for bit in (0,1))
        a=min(q,key=q.get);return q[a],a,q
    v,a,q=dock((-1,-1))
    return dict(late_latency=late_latency,optimal=a,value=v,root=q)
if __name__=='__main__':
    data=[solve(x) for x in (0,3)];assert data[0]['optimal']=='leave' and data[0]['value']==.25
    assert data[1]['optimal']=='read0' and data[1]['value']==.5 and data[1]['root']['leave']==4
    Path(__file__).with_suffix('.json').write_text(json.dumps(data,indent=2)+'\n')
