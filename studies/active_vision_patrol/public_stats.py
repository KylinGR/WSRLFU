"""Convert first-party native study outputs to anonymous sufficient statistics and a per-decision commitment."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import gzip,json
from planner import contextual,token,valid,ORDERS,POLICIES

def digest(x):
    return sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def export(study,dest):
    train=[json.loads(l) for l in (study/'training_records.jsonl').read_text().splitlines()]
    spec=json.loads((study/'geometry.json').read_bytes());audit=json.loads((study/'audit.json').read_bytes())
    results=json.loads((study/'results.json').read_bytes())
    gold=json.loads((study/'gold.json').read_bytes())
    jobs=[j for j in spec['jobs'] if j['id'] in gold]
    homes=sorted({j['home'] for j in jobs});sequences=sorted({j['sequence'] for j in jobs})
    logs={(r['id'],r['policy'],r['q']):r for p in sorted(study.glob('live_*.jsonl.gz')) for ln in gzip.open(p,'rt') if (r:=json.loads(ln))}
    tr=[[contextual(r['obs']['F']),[token(r['obs'][k]) for k in 'LRM'],
         [int(valid(r['obs'][k],r['gold'][k])) for k in 'LRM']] for r in train]
    test=[];signatures=[]
    for i,j in enumerate(jobs):
        obs={}
        for p in POLICIES:
            for q in ORDERS:
                r=logs[j['id'],p,q]
                for k,v in r['readings'].items():
                    assert k not in obs or obs[k]==v
                    obs[k]=v
                signatures.append([i,p,q,r['purchased'],r['response'],r['certificate']])
        assert set(obs)==set('FLRM')
        test.append(dict(home=homes.index(j['home']),record=sequences.index(j['sequence']),meters=j['path_m'],
            front=contextual(obs['F']),token=[token(obs[k]) for k in 'LRM'],
            qualified=[int(valid(obs[k],gold[j['id']][k])) for k in 'LRM'],
            reference=[gold[j['id']][k]['ref'] for k in 'LRM']))
    anon=dict(training=tr,test=test,trajectory_signature=digest(signatures))
    expected={k:v for k,v in results.items() if k not in ('source_recordings','test_homes','matched','geometry')}
    expected['test_recordings']=len(sequences);expected['home_count']=len(homes)
    expected['matched']={p:dict(semantic_intervention=r['semantic_intervention'],home={str(homes.index(h)):v for h,v in r['home'].items()}) for p,r in results['matched'].items()}
    expected['endpoint_pair_outcomes']=audit['contingent_switched_position_support_pairs']
    for n,obj in [('action_statistics',anon),('expected_public',expected)]:
        (dest/(n+'.json')).write_text(json.dumps(obj,separators=(',',':'),sort_keys=True)+'\n')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('destination',type=Path)
    export(Path(__file__).resolve().parent,p.parse_args().destination)
