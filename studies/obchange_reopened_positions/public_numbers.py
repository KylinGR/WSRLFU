"""Rebuild or check the aggregate public exhibit from locally reconstructed source responses."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT/name).read_bytes())


def summarize():
    obs=load('observations.json'); results=load('results.json')
    audit=load('audit.json'); search=load('search_results.json')
    rays=load('native_rays.json')
    jobs=json.loads(gzip.decompress((ROOT/'decisions.json.gz').read_bytes()))
    visits=Counter(v['room'] for v in obs['visits'].values())
    matched=[j for j in jobs if j['runs']['geometry']['now']]
    panel=results['finite_panels']['geometry']
    def shift(index,mode,eps):
        row=panel[f'{index}/{mode}/{eps}']
        return {k:row.get(k,0) for k in ('historical_reopens','historical_bytes','SHIFT_large','SHIFT_small','SHIFT_borderline','SHIFT_unknown','read_large','read_small','read_borderline')} | {
            'disagrees_with_full_count':sum(v for k,v in row.items() if k.startswith('disagree_'))}
    seek={}
    for mode,limits in search['pooled'].items():
        seek[mode]={k:{n:r[n] for n in ('positive','undetermined','whole_bundles','bytes','first_miss','refuted_first_miss_disappearance','unverified_first_miss_disappearance')} for k,r in limits.items()}
    patches=[s for pair in obs['geometric_checks'].values() for s in pair.values()]
    geom=results['patch']['all'].copy()
    geom['nominal_nine_of_nine']=sum(all(x>=2 for x in s['cell_counts'][0]) for s in patches if s['state']=='measured')
    geom['among_unwitnessed_names']=dict(Counter(j['patch'] for j in jobs if not j['runs']['geometry']['now']))
    geom['maximum_nearest_table_center_difference_m']=max(s['center_gap'] for s in patches if 'center_gap' in s)
    prior_visits={(j['room'],j['prior']) for j in jobs}
    bytes_per={(v['room'],v['visit'],int(i)):p['bundle_bytes'] for v in obs['visits'].values() for i,p in v['planes'].items()}
    index_sources={key for key in bytes_per if key[:2] in prior_visits}
    current_sources={(j['room'],j['current'],p) for j in jobs for p in j['runs']['geometry']['current_planes']}
    all_used=index_sources|current_sources
    return {
       'global_cache_including_index':{'unique_bundles':len(all_used),'compressed_bytes':sum(bytes_per[k] for k in all_used)},
       'distinct_historical_names':len({j['name'] for j in jobs}),
       'original_archive_md5':obs['md5'],'original_archive_bytes':obs['source_bytes'],
       'visits':sum(visits.values()),'visits_by_room':dict(visits),'adjacent_pairs':sum(v-1 for v in visits.values()),
       'prior_name_tickets':len(jobs),'now_reports':len(matched),'now_prior_coordinate_reopens':0,
       'unmatched_now_tickets':len(jobs)-len(matched),'audit_old':dict(Counter(j['audit_old'] for j in jobs)),
       'audit_current':dict(Counter(j['audit_current'] for j in jobs)),
       'shift':{index:{mode:{eps:shift(index,mode,eps) for eps in ('0','0.05','0.1')}
                       for mode in ('full','prefetch','certificate','lazy','midpoint')} for index in ('broad','grid')},
       'per_room':results['per_room'],'search':seek,'per_room_search':{r:{m:[d[m]['1']['positive'],d[m]['all']['whole_bundles']] for m in ('nearest','plane_id','trained')} for r,d in search['by_room'].items()},
       'cold_current':{k:panel['grid/full/0.05'][k] for k in ('current_bytes','current_probes')},
       'global_cache':results['warm_combined'],'index_construction':results['historical_index_construction'],
       'exact_coordinate_cache':load('retained_control.json'),'support_patch':geom,
       'depth_rays':{k:rays[k] for k in ('anchors','old_control','later_nominal_clear','later_robust_clear')} |
         {'frame_counts':{k:rays[k]['counts'] for k in ('old','current')}},
       'decision_audit':{k:audit[k] for k in ('jobs','valid_rank_and_index_checks_at_e05','strictly_needed_reads_in_checks','status')},
       'source_audit':load('source_verification.json')
    }


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'public_summary.json')
    args=parser.parse_args(); report=summarize()
    if args.check:
        if json.loads(args.output.read_bytes())!=report:raise SystemExit('Aggregate exhibits differ')
        print('Aggregate exhibits match')
    else:
        args.output.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
