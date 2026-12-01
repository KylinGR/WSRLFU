"""Recompute finite conditional information by joint-minus-marginal entropy and check prefix refinements."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path

HORIZONS=(1,2,3,5,8,12)
def frozen(x):return tuple(frozen(v) for v in x) if isinstance(x,list) else x
def entropy(labels):
    c=Counter(labels);n=sum(c.values())
    return math.log2(n)-math.fsum(i*math.log2(i) for i in c.values())/n

def check(raw,expected,out):
    data=json.loads(raw.read_bytes());reference=json.loads(expected.read_bytes());n=len(data)
    rows=[(frozen(key),source,vis,frozen(actions)) for key,source,vis,actions in data]
    assert n==len({(k,s) for k,s,v,c in rows})
    assert all(actions and len(actions)<=12 and all(c[0]=='move' for c in actions[:-1]) and
               (len(actions)==12 or actions[-1][0]=='sign') for _,_,_,actions in rows)
    groups=defaultdict(list)
    for i,(k,src,vis,actions) in enumerate(rows):groups[k].append(i)
    assert min(len(ix) for ix in groups.values())>=2
    group_entropy=entropy(k for k,s,v,c in rows);sizes=Counter(map(len,groups.values()))
    models={};values={};alphabet={};pure={}
    for model in ('prior_source','prior_target_visibility',*[f'{t}/{h}' for t in ('commands','commands_and_prior_visibility') for h in HORIZONS]):
        if model=='prior_source':output=[s for k,s,v,c in rows]
        elif model=='prior_target_visibility':output=[v for k,s,v,c in rows]
        else:
            t,h=model.split('/');h=int(h)
            output=[(c[:h],v) if t=='commands_and_prior_visibility' else c[:h] for k,s,v,c in rows]
        values[model]=output
        q={k:len({output[i] for i in ids}) for k,ids in groups.items()};alphabet[model]=q
        pure[model]={k for k,v in q.items() if v==1};kdist=Counter(q.values())
        bits=entropy((k,output[i]) for i,(k,s,v,c) in enumerate(rows))-group_entropy
        fixed=sum(len(ix)*math.ceil(math.log2(q[k])) for k,ix in groups.items())/n
        observed=dict(histories=n,groups=len(groups),no_detail_groups=len(pure[model]),no_detail_histories=sum(len(groups[k]) for k in pure[model]),
                      conditional_bits=bits,mean_fixed_length_bits=fixed)
        for k,v in observed.items():
            if isinstance(v,int):assert reference[model][k]==v
            else:assert abs(reference[model][k]-v)<1e-12,(model,k,v,reference[model][k])
        models[model]=dict(**observed,group_alphabet_size_histogram=dict(sorted(kdist.items())),
            max_minimal_alphabet=max(q.values()),sum_of_minimal_group_alphabets=sum(q.values()))
    diagnostics={}
    for cls in ('commands','commands_and_prior_visibility'):
        for h1,h2 in zip(HORIZONS,HORIZONS[1:]):
            a,b=f'{cls}/{h1}',f'{cls}/{h2}';growing=0
            for k,ix in groups.items():
                # Each finer output cell must be a subset of exactly one earlier output cell.
                parent={}
                for i in ix:
                    if values[b][i] in parent:assert parent[values[b][i]]==values[a][i]
                    parent[values[b][i]]=values[a][i]
                assert alphabet[b][k]>=alphabet[a][k];growing+=int(alphabet[b][k]>alphabet[a][k])
            assert pure[b]<pure[a] and growing>0
            assert models[b]['conditional_bits']>models[a]['conditional_bits']
            assert models[b]['mean_fixed_length_bits']>models[a]['mean_fixed_length_bits']
            diagnostics[cls+'/'+str(h1)+'-'+str(h2)]=dict(groups_with_strictly_larger_minimal_alphabet=growing,groups_with_same_alphabet=len(groups)-growing)
    residual=[]
    for h in HORIZONS:
        cmd=f'commands/{h}';joint=f'commands_and_prior_visibility/{h}'
        assert all(alphabet[cmd][k]<=alphabet[joint][k]<=len(v) for k,v in groups.items())
        residual.append(models[joint]['conditional_bits']-models[cmd]['conditional_bits'])
    assert all(x>=-1e-12 for x in residual) and all(x>=y-1e-12 for x,y in zip(residual,residual[1:]))
    result=dict(rows=n,groups=len(groups),group_size_histogram=dict(sorted(sizes.items())),weight='Equal weight to each observed predecessor row; group probability equals its number of predecessor rows divided by 1517.',
                raw_traces_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),released_summary_sha256=hashlib.sha256(expected.read_bytes()).hexdigest(),
                aggregate={'aggregate_strict_entropy_increases_for_both_queries':True,'all_groups_satisfy_weak_prefix_monotonicity':True,'registered_horizons':HORIZONS},
                models=models,monotonicity=diagnostics,remaining_prior_visibility_bits_given_commands=residual)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('raw','expected','output'):p.add_argument(k,type=Path)
    a=p.parse_args();check(a.raw,a.expected,a.output)
