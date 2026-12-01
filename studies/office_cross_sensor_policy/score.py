"""Summarize every policy, revisit, missing receipt and common paired support."""
from collections import Counter
from pathlib import Path
import json
import hashlib
ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/'registered_ray_patrol'
METHODS=['full','paired','independent_identity','midpoint','nearer','stale','wrong_date']

def read(p): return json.loads(p.read_text())

def result(sign,reference):
    if not sign: return 'withheld'
    if not reference: return 'unverified'
    return 'confirmed' if sign==reference else 'contradicted'

def tabulate(rows,observations,known):
    ans=dict(scheduled=len(rows),legal=sum(r['eligible'] for r in rows)); counts={}; over=set(); regional=Counter(); independent_images=set(); visits=set(); frame_status=Counter(); prior_queries=0
    support_pairs={}
    for m in METHODS:
        c=Counter(); pairs={'A':Counter(),'B':Counter()}
        for r in rows:
            if not r['eligible']:c['no_opportunity']+=1;continue
            key=r['visit'],r['query']; o=observations[key];a=r['methods'][m];s=a['sign'];i=a['choice']; c['n']+=1;c['reads']+=a['reads'];c['certificates']+=a['cert']; c['positive_issued']+=int(s==1);c['negative_issued']+=int(s==-1)
            for tier,refs in [('A',[o['regional']]*2),('B',o['strict'])]:
                ref=refs[i]; out=result(s,ref); c[tier+'_'+out]+=1;c[tier+'_reference_known']+=int(ref!=0)
                if out=='confirmed':c[tier+('_confirmed_surface' if s==1 else '_confirmed_through')]+=1
                if out=='contradicted':c[tier+('_contradicted_surface' if s==1 else '_contradicted_through')]+=1
                base=r['methods']['paired'];pbase=base['sign'];bref=refs[base['choice']]
                if bref and ref and pbase and s:
                    pairs[tier]['common_issued_and_judged']+=1;pairs[tier]['paired_confirmed']+=int(bref==pbase);pairs[tier]['other_confirmed']+=int(ref==s)
            c['B_reason_'+o['strict_reason'][i]]+=1
        counts[m]=c;support_pairs[m]=pairs
    for r in rows:
        if not r['eligible']:continue
        key=r['visit'],r['query']; o=observations[key]; regional[o['regional_reason']]+=1;prior_queries+=r['prior_imager_query']
        for v in o['audit']+o['paid']:
            frame_status[v['status']]+=1
            if v['status']=='measured':
                f=v['source_sha256']; independent_images.add(f);visits.add(r['visit']);
                if f in known: over.add(f)
    ans.update(policy=counts,common_with_partial=support_pairs,regional_reasons=regional,pixel_visits=sorted(visits),distinct_imager_frames=len(independent_images),prior_frame_overlap=len(over),prior_queries=prior_queries,acquisition_status=frame_status)
    return ans

def run():
    rows=read(ROOT/'policies.json');raw=read(ROOT/'observations.json');obs={(v['visit'],v['query']):v for v in raw['rows']}; assert len(obs)==174
    prior=next(r for r in read(PRIOR/'depth_crosscheck.json')['cases'] if r['visit']=='office1-6');old=prior['phases']['office1-6']; seen={x['source_sha256'] for x in old['audit_stations']+old['paid_stations']}; oldkey=prior['visit'],prior['query'];assert obs[oldkey]['regional']==old['reference'];check={(v['station'],v['source_sha256'],v['receipt']) for v in old['audit_stations']+old['paid_stations']};now={(v['station'],v['source_sha256'],v['sign']) for v in obs[oldkey]['audit']+obs[oldkey]['paid'] if v['status']=='measured'};assert now==check
    no_prior_frames=set(k for k,x in obs.items() if not any(v.get('source_sha256') in seen for v in x['audit']+x['paid']))
    subsets=dict(all=rows,new_query=[r for r in rows if not r['prior_imager_query']],new_recording=[r for r in rows if r['visit']!='office1-6'],extra_cert=[r for r in rows if r.get('extra')],midpoint_diff=[r for r in rows if r.get('mid_diff')],no_prior_frame_legal=[r for r in rows if (r['visit'],r['query']) in no_prior_frames]);subsets.update({v:[r for r in rows if r['visit']==v] for v in sorted({r['visit'] for r in rows})});subsets.update({'extra_'+v:[r for r in rows if r.get('extra') and r['visit']==v] for v in sorted({r['visit'] for r in rows})})
    results={label:tabulate(sel,obs,seen) for label,sel in subsets.items()}
    assert results['all']['legal']==174 and results['new_query']['legal']==173 and results['extra_cert']['legal']==34 and results['midpoint_diff']['legal']==5
    for report in results.values():
        for m in METHODS:
            c=report['policy'][m]
            for tier in ['A','B']:
                assert sum(c[tier+'_'+t] for t in ['withheld','unverified','confirmed','contradicted'])==report['legal']
                assert all(c[k]==report['policy']['full'][k] for k in c if k.startswith(tier+'_')) if m=='paired' else True
    (ROOT/'results.json').write_text(json.dumps(dict(prior_case_all_station_measurements_exactly_reproduced=len(check),acquisition=raw['metadata'],cohorts=results),sort_keys=True,indent=2)+'\n')
    for label,report in results.items():
        if label.startswith('extra_office'):continue
        print(label,report['scheduled'],report['legal'],[(m,[(report['policy'][m][tier+'_'+t]) for tier in ['A','B'] for t in ['confirmed','contradicted','unverified','withheld']]) for m in ['paired','midpoint','stale','wrong_date']])

if __name__=='__main__':run()
