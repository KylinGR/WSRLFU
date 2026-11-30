from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import hashlib,json,sys
from compiler import Diagram,menus,syntax,enumerate_proofs,materialize,truth
HERE=Path(__file__).resolve().parent
ISSUE=HERE.parent/'issued_semantic_claims'
def writers():
    engines={};diagram=Diagram();checks=Counter()
    for family,exprs in menus().items():
        nodes=[diagram.compile(e) for e in exprs];assert nodes[0]==nodes[1]
        for i,(expr,node) in enumerate(zip(exprs,nodes)):
            def bdd(o,v,k=node):return diagram.cert(k,o,v)
            def brute(o,v,e=expr):return enumerate_proofs(e,o,v)
            def syn(o,v,e=expr):return syntax(e,o,v)
            for obs in product((-1,0,1),repeat=3):
                for v in (0,1):
                    c=bdd(obs,v);r=brute(obs,v);s=syn(obs,v)
                    assert c==r and all(any((m&k)==k for k in c) for m in s)
                    checks['value_and_witness_checks']+=1
            for name,fn in [('compiled',bdd),('syntax',syn),('completion',brute)]:
                engines[family,i,name]=lru_cache(None)(lambda obs,f=fn:materialize(f,obs))
    return engines,dict(checks,diagram_nodes=len(diagram.nodes))
def act(fn,sign):
    before=(sign[0],sign[1],-1);v,receipt=fn(before)
    if v is not None:return 2,(v,receipt)
    if any(fn((sign[0],sign[1],f))[0] is not None for f in (0,1)):
        return 3,fn(sign)
    return 2,(v,receipt)
def eval_test():
    lock=json.loads((HERE/'lock.json').read_text())
    assert all(hashlib.sha256((HERE/k).read_bytes()).hexdigest()==v for k,v in lock['files'].items())
    assert (ISSUE/'authorization.sha256').read_text().strip()==hashlib.sha256((ISSUE/'authorization.json').read_bytes()).hexdigest()
    eng,checks=writers()
    rows=[json.loads(s) for s in (ISSUE/'test_values.jsonl').read_text().splitlines()]
    assert len(rows)==242
    counts={};matched=Counter();class_names=('chair','sofa','toilet')
    for r in rows:
        model=r['channels']['context']
        for j,c in enumerate(class_names):
            sign=tuple(s[j] if g[j]>=950 else -1 for s,g in zip(model['sign'],model['grade']))
            gold=tuple(v[j] for v in r['gold'])
            for f in menus():
                pair={}
                for i in (0,1):
                    for meth in ('compiled','syntax','completion'):
                        key=(f,i,meth);res=act(eng[key],sign);pair[i,meth]=res
                        n,(v,wit)=res;s=counts.setdefault('/'.join(map(str,key)),Counter());s['jobs']+=1;s['reads']+=n;s['paid_third']+=int(n==3)
                        if v is None:s['unknown']+=1;continue
                        licensed=all(gold[t]==sign[t] and (sign[t]==0 or r['iou'][t][j]>=.5) for t in wit)
                        for completion in product(*[([0,1] if b<0 else [b]) for b in gold]):
                            if truth(menus()[f][i],completion)!=v:licensed=False
                        s['supported' if licensed else 'unsupported']+=1
                    assert pair[i,'compiled']==pair[i,'completion']
                assert pair[0,'compiled']==pair[1,'compiled'];matched[f+'/pairs']+=1
                matched[f+'/syntax_different_route']+=int(pair[0,'syntax'][0]!=pair[1,'syntax'][0])
                matched[f+'/syntax_different_answer']+=int(pair[0,'syntax'][1][0]!=pair[1,'syntax'][1][0])
    out=dict(test_visits=len(rows),logical_checks=checks,results=counts,paired=matched)
    (HERE/'results.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='verify':print(writers()[1])
    else:eval_test()
