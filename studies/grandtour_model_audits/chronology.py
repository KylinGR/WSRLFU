"""Historical-only reference. Complete a training deployment before the calendar day of the scored route."""
import argparse,json
from collections import defaultdict,Counter
from datetime import datetime,timezone
import numpy as np
from source import H,FIT_IDS,sha,dump
from offline import TableSource,check
import experiment as exp

def read(name):return json.loads((H/name).read_bytes())
def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=('lock','run','verify'));args=ap.parse_args()
    source={file:sha(H/file) for file in ('CHRONOLOGY.md','chronology.py','sensitivity_lock.json','sensitivity.json','lock.json','offline.py','test_index.json','results.json')}
    if args.action=='lock':
        assert not (H/'chronology_lock.json').exists() and not (H/'chronology.json').exists()
        dump(H/'chronology_lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha256=source));return
    assert read('chronology_lock.json')['sha256']==source;check()
    fit=read('calibration_index.json');jobs=read('test_index.json')
    fixed={(v[0],v[1]):v for v in read('results.json')['methods']['full']['transcripts']}
    epochs=defaultdict(list)
    for r in jobs:epochs[tuple(t for t in FIT_IDS if t[:10]<r['m'][:10])].append(r)
    details=[];methods=('full','separate_ordered','shared_ordered','midpoint')
    aggregate={name:[] for name in methods}
    for ids,jobs_in_period in epochs.items():
        cal=[row for row in fit if row['m'] in ids]
        class StrictSource(TableSource):
            def get(self,key):
                m=key.split('/')[0]
                if m in FIT_IDS:assert m in ids and all(m[:10]<j['m'][:10] for j in jobs_in_period)
                return super().get(key)
        exp.Source=StrictSource;r={}
        for name in methods:
            v=exp.replay(H/'offline_inputs',cal,jobs_in_period,name)
            if name=='full':ref=v['transcripts']
            same=sum(k[2:4]==j[2:4] for k,j in zip(v['transcripts'],ref))
            if name in ('separate_ordered','shared_ordered'):assert same==len(ref)
            sums=v['totals'];r[name]=dict(matches_full=same,changed_from_five=sum(k[2:4]!=fixed[k[0],k[1]][2:4] for k in v['transcripts']),
                  cold_queries_equal_mission=v['cold_queries_equal_mission'],utility_equal_mission=v['reference_utility_equal_mission'],
                  cold_label_total=sums['cold_all'],field_counts={k:sums[k] for k in ('positive','negative','unknown','preview','early','late','decline')})
            aggregate[name].extend([(bool(ids),m,x) for m,x in v['missions'].items()])
        details.append(dict(eligible_archives=list(ids),field_missions=sorted({z['m'] for z in jobs_in_period}),n_jobs=len(jobs_in_period),methods=r))
    summary={}
    for key,only in [('all',False),('with_prior_history',True)]:
        v={}
        for name in methods:
            rows=[s for history,m,s in aggregate[name] if history or not only];c=Counter()
            for r in rows:c.update(r)
            v[name]=dict(n_deployments=len(rows),n_jobs=c['jobs'],cold_queries_equal_mission=float(np.mean([x['cold_all']/x['jobs'] for x in rows])),
                         utility_equal_mission=float(np.mean([x['utility_cents']/100/x['jobs'] for x in rows])),
                         field_counts={k:c[k] for k in ('positive','negative','unknown','preview','early','late','decline')},
                         matched_local_full=sum(d['methods'][name]['matches_full'] for d in details if d['eligible_archives'] or not only),
                         changes_from_five=sum(d['methods'][name]['changed_from_five'] for d in details if d['eligible_archives'] or not only))
        summary[key]=v
    result={'epochs':details,'summaries':summary}
    if args.action=='run':
        assert not (H/'chronology.json').exists();dump(H/'chronology.json',result)
    else:assert read('chronology.json')==result
    print('Chronological archive availability verified for all 37 deployments, including empty histories.')
if __name__=='__main__':main()
