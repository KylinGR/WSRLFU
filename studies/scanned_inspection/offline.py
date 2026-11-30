"""Refit the planning model, replay all purchases and recompute scores from public anonymous numerical observations."""
import argparse,gzip,json,hashlib
from pathlib import Path
from itertools import product
from service import POLICIES,locked_bank,decide
from evaluate import score
from planner import PAIRS,MODES,READ,METRE,NODES
HERE=Path(__file__).resolve().parent
def read(path):return json.loads(gzip.decompress(path.read_bytes()))
def run(folder):
    trees=[]
    for scene,seed,label,nodes in read(folder/'training.json.gz'):
        paths={}
        for p,(sym,loc,travel,duplicate) in zip(NODES,nodes):
            paths[p]={'symbol':sym,'localized':loc,'travel':travel,'pixels':duplicate,'segmentation':bool(label) if label else None}
        trees.append(dict(scene=scene,seed=seed,paths=paths))
    models,fit=locked_bank(trees)
    assert json.loads(json.dumps(fit))==json.loads((HERE/'fit.json').read_bytes())
    records=[];assignments=0
    for scene,seed,summary,dist in read(folder/'purchased.json.gz'):
        raw={k:{'symbol':sym,'localized':ok,'travel':travel,'blocked':blocked,'net':net} for k,sym,ok,travel,blocked,net in summary}
        jobs={};opened=set()
        for pair,m,p in product(PAIRS,MODES,POLICIES):
            model=models[pair];path='';hist=[]
            while True:
                opened.add(path);hist.append(raw[path]['symbol'])
                a=decide(model,pair,m,p,path,hist)
                if a=='stop': break
                assert len(path)<3 and a in ('L','R','F');path+=a
            chosen=model.proof([{'symbol':s} for s in hist],m)
            good=bool(chosen and all(raw[path[:i]]['localized'][c] for c,i in zip(pair,chosen)))
            metres=sum(raw[path[:i]]['travel'] for i in range(1,len(path)+1))
            blocked=sum(raw[path[:i]]['blocked'] for i in range(1,len(path)+1))
            jobs['/'.join(('+'.join(pair),m,p))]=dict(path=path,proof=chosen,supported=good,unsupported=bool(chosen and not good),metres=metres,net_displacement=raw[path]['net'],collided_steps=blocked,return_utility=(1 if good else -1 if chosen else 0)-(READ*len(path)+METRE*metres))
            assignments+=1
        assert opened==set(raw)
        records.append({'scene':scene,'seed':seed,'jobs':jobs,'paths':raw,'separations':dist})
    result=score(records);expected=json.loads((HERE/'results.json').read_bytes())
    assert result==expected
    from retained import calculate
    partial=calculate(records,fit['precision'])
    from components import summarize
    descriptive=summarize(records)
    assert descriptive==json.loads((HERE/'components.json').read_bytes())
    assert partial==json.loads((HERE/'retained.json').read_bytes())
    return {'status':'passed','deferred_individual_sightings':partial,'training_route_trees':len(trees),'test_starts':len(records),'all_contract_policy_assignments':assignments,'registered_joint_positive':result['registered_joint_positive'],'supported':{p:m['supported'] for p,m in result['policies'].items()},'primary':result['primary'],'results_sha256':hashlib.sha256((HERE/'results.json').read_bytes()).hexdigest()}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=HERE/'public');a=p.parse_args();print(json.dumps(run(a.data),indent=2))
