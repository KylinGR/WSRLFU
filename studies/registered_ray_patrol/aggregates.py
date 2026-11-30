"""Release aggregate per-visit counts and reproduce the reported comparisons offline."""
import argparse,json,math
from pathlib import Path
BASE=Path(__file__).resolve().parent
def build():
    full=json.loads((BASE/'results.json').read_text());cert=json.loads((BASE/'certificate_results.json').read_text());paired=json.loads((BASE/'paired_visits.json').read_text());out={}
    for nm,v in full['main']['test_per_visit'].items():
        p=v['policy'];A={k:[a['correct'],a['contradicted'],a['emitted_unverified'],a['withheld']] for k,a in p.items()}
        out[nm]=dict(queries=v['total'],legal=v['legal'],reference_transition=v['old_now'],policy_counts=A,cold_k16=cert['k16_witness']['cold']['per_visit'][nm],latent_k16=cert['k16_latent']['cold']['per_visit'][nm],paired=paired['visits'][nm])
    summary=dict(heldout=out,predefined_tolerances={n:{'test_queries':full[n]['test']['total'],'eligible':full[n]['test']['legal'],'reference_transition':full[n]['test']['old_now']} for n in ('main','tight','wide')},pooled_pair_contrasts=paired['contrasts'],warm={k:{t:a['queries'] for t,a in v['total']['methods'].items()} for k,v in cert['k16_witness'].items()})
    (BASE/'aggregate_counts.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
def check(file):
    d=json.loads(file.read_text());v=list(d['heldout'].values());assert len(v)==12 and sum(r['queries'] for r in v)==1050 and sum(r['legal'] for r in v)==479 and sum(r['legal']>0 for r in v)==9
    counts={}
    for nm in v[0]['policy_counts']:
        a=[sum(x['policy_counts'][nm][j] for x in v) for j in range(4)];assert sum(a)==479;counts[nm]=a
    queries={n:sum(x['cold_k16']['methods'][n]['queries'] for x in v) for n in v[0]['cold_k16']['methods']}
    assert counts['old']==[211,10,150,108] and counts['nearest']==[204,1,57,217] and queries['paired']==7890 and queries['full']==13060
    physical=sum(x['cold_k16']['methods']['paired']['physical'].get('correct',0) for x in v);assert physical==209
    latent=sum(x['latent_k16']['methods']['paired']['certified'] for x in v);assert latent==444
    return dict(eligible=479,visits_with_menus=9,heldout_visits=12,primary_sensor_outcomes=counts,cold_model_lookups=queries,paired_k16_corrob=physical,permanent_missing_certified=latent,passed=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--build',action='store_true');p.add_argument('--input',type=Path,default=BASE/'aggregate_counts.json');a=p.parse_args()
    if a.build:build()
    print(json.dumps(check(a.input),indent=2))
