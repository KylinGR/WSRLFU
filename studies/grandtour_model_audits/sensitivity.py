"""Evaluate preregistered archive-location and prior-review controls on the original fixed routes."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import experiment as exp
from offline import TableSource,check,past_tables
from source import H,FIT_IDS,sha,dump

LOCATIONS = {
    'ETH Polyterrasse': FIT_IDS[:1],
    'Jungfraujoch': FIT_IDS[1:3],
    'Grindelwald': FIT_IDS[3:4],
    'Pilatus': FIT_IDS[4:5],
}
MODES=('full','separate_ordered','shared_ordered','midpoint','fixed')
ARCHIVE_FILES=('SENSITIVITY.md','sensitivity.py','offline.py','lock.json','results.json',
               'calibration_index.json','test_index.json','offline_inputs/source_hashes.json',
               'offline_inputs/past.json','offline_inputs/field.json')

def read(name):
    return json.loads((H/name).read_bytes())

def certify_location(past,jobs,original):
    summary={}
    for loc,excluded in LOCATIONS.items():
        kept=[x for x in past if x['m'] not in excluded]
        class RestrictedSource(TableSource):
            def get(self,key):
                assert key.split('/')[0] not in excluded
                return super().get(key)
        exp.Source=RestrictedSource
        methods={m:exp.replay(H/'offline_inputs',kept,jobs,m) for m in MODES}
        output={}
        ref=methods['full']['transcripts']
        for m,r in methods.items():
            t=r['totals']
            agreement=sum(a[2:4]==b[2:4] for a,b in zip(r['transcripts'],ref))
            if m in ('separate_ordered','shared_ordered'):
                assert agreement==len(jobs)
            output[m]={'matches_fold_plan':agreement,'cold_labels_equal_mission':r['cold_queries_equal_mission'],
                       'global_new_labels':r['global_distinct_label_queries'],
                       'global_xyz_bytes':r['global_compressed_xyz_bytes'],'global_blocks':r['global_chunks'],
                       'utility_equal_mission':r['reference_utility_equal_mission'],
                       'field_counts':{k:t[k] for k in ('positive','negative','unknown','preview','early','late','decline')}}
        summary[loc]={'excluded_deployments':list(excluded),'remaining_tickets':len(kept),
                      'remaining_keys':sum(k is not None for r in kept for k in r['keys']),
                      'changed_first_actions_from_five_source':sum(a[2]!=b[2] for a,b in zip(ref,original)),
                      'changed_complete_bookings_from_five_source':sum(a[2:4]!=b[2:4] for a,b in zip(ref,original)),
                      'methods':output}
    return summary

def prior_review(past,jobs,original):
    d=H/'offline_inputs';truth=past_tables(d,True)['source_outcomes'];keys=sorted(truth)
    shuffled=[]
    for s in range(16):
        rng=np.random.default_rng(1892800001+s)
        shuffled.append([keys[i] for i in rng.permutation(len(keys))])
    by_n={}
    for size in (0,88,176,264,352):
        entries={}
        for method in MODES[:3]:
            observations=[]
            for order in shuffled:
                src=TableSource(d,FIT_IDS);e=exp.Engine(past,method,src)
                e.cache={k:truth[k] for k in order[:size]}
                lookup={};num=0
                for job,gold in zip(jobs,original):
                    origin=(job['age'],job['speed'])
                    if origin not in lookup:lookup[origin]=e.decide(*origin)[0]
                    root=lookup[origin];end=root
                    if root=='preview':
                        stat=origin+(job['status'],)
                        if stat not in lookup:lookup[stat]=e.decide(*stat)[0]
                        end=lookup[stat]
                    assert (root,end)==tuple(gold[2:4])
                    num+=1
                assert num==len(jobs) and src.calls==len(e.cache)-size
                observations.append([src.calls,len(e.cache),src.bytes,len(src.blocks)])
            arr=np.asarray(observations)
            names=('additional_labels','total_known','additional_xyz_bytes','additional_blocks')
            entries[method]={name:{'min':int(arr[:,i].min()),'median':float(np.median(arr[:,i])),'max':int(arr[:,i].max())} for i,name in enumerate(names)}
            entries[method]['raw_inventory_results']=observations
        by_n[str(size)]=entries
    return by_n

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=('lock','run','verify'));a=ap.parse_args()
    record={name:sha(H/name) for name in ARCHIVE_FILES}
    if a.action=='lock':
        assert not (H/'sensitivity_lock.json').exists() and not (H/'sensitivity.json').exists()
        dump(H/'sensitivity_lock.json',{'utc':datetime.now(timezone.utc).isoformat(),'sha256':record});return
    assert read('sensitivity_lock.json')['sha256']==record
    check();hist=read('calibration_index.json');jobs=read('test_index.json');gold=read('results.json')['methods']['full']['transcripts']
    results={'test_jobs':len(jobs),'test_deployments':len({x['m'] for x in jobs}),
             'location_exclusions':certify_location(hist,jobs,gold),
             'pre_reviewed_historical_inventories':prior_review(hist,jobs,gold)}
    if a.action=='run':
        assert not (H/'sensitivity.json').exists();dump(H/'sensitivity.json',results)
    else:assert results==read('sensitivity.json')
    print('Four archive-location shifts and 240 method/inventory configurations fully checked.')
if __name__=='__main__':main()
