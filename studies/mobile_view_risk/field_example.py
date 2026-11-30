"""Post-evaluation illustration: list every registered alpha=.05 truth-to-provenance decision change."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import statistics

def source_stats(cache,registry,part):
    spans=[];tot=Counter();skies=Counter();valid=[];cat=defaultdict(Counter);present=Counter()
    for r in registry[part]:
        src=json.loads((cache/r['video_id']/'source.json').read_text())
        spans.append(src['times'][-1]-src['times'][0]);valid.append(src['valid_paired_frames'])
        skies[r['sky_direction']]+=1;tot['crc_and_digest_members']+=len(src['members'])
        tot['selected_frames']+=len(src['times'])
    return {'visits':len(spans),'source_members':tot['crc_and_digest_members'],'selected_frames':tot['selected_frames'],
            'sky_direction_counts':dict(skies),'eligible_frame_count_per_visit_min_median_max':[min(valid),statistics.median(valid),max(valid)],
            'registered_time_span_seconds_min_median_max':[min(spans),statistics.median(spans),max(spans)]}

def main(root,cache,geometry):
    registry=json.loads((root/'registry.json').read_text());rows=list(map(json.loads,(root/'visit_records.jsonl').read_text().splitlines()))
    source={str(r['visit_id']):r for r in rows};videos={r['visit_id']:r['video_id'] for r in registry['test']}
    order={r['visit_id']:i for i,r in enumerate(registry['test'])}
    plans=defaultdict(dict)
    with gzip.open(root/'decisions.jsonl.gz','rt') as f:
        for line in f:
            t=json.loads(line)
            if t['schedule']=='priority_stop':plans[(t['visit_id'],t['query'])][t['method']]=t
    def describe(k,v):
        vis,job=k;name=job.split('/')[0];case=[]
        for f in source[vis]['frames']:
            case.append({'frame_id':f['frame_id'],'detector_score':f['score'][name],'qualifying_source':f['gold'][name],
                         'cited_box_best_source_iou':f['witness_iou'][name]})
        return {'visit_id':vis,'video_id':videos[vis],'query':job,'frames':case,
                'decisions':{method:{k:stats[k] for k in ('level','mask','answer','outcome')} for method,stats in v.items()}}
    changes=[];mismatch=None;total=Counter()
    for k,v in sorted(plans.items(),key=lambda pair:(order[pair[0][0]],pair[0][1])):
        t=v['truth_only']['outcome'];p=v['provenance']['outcome'];total[(t,p)]+=1
        if t!=p or v['truth_only']['answer']!=v['provenance']['answer']:changes.append(describe(k,v))
        if p=='true_unsupported' and mismatch is None:mismatch=describe(k,v)
    result={'evaluation_alpha':.05,'explanation':'All changes in answer or audit status between truth-only and provenance calibration. First retained right-answer/wrong-witness example in registry and then alphabetical query order.',
            'status_pairs':[[a,b,n] for (a,b),n in sorted(total.items())],'every_change':changes,'first_persisting_unsupported':mismatch,
            'primary_priority_purchase_count':{m:dict(Counter(v[m]['frames'] for v in plans.values())) for m in ('naive','truth_only','provenance','raw_joint')},
            'source':{p:source_stats(cache,registry,p) for p in ('calibration','test')},
            'independent_source_geometry':{p:json.loads((geometry/('semantic-arkit-'+p+'-geometry.json')).read_text()) for p in ('calibration','test')}}
    for rowsplit,part in [('calibration','calibration'),('evaluation','test')]:
        rr=[r for r in rows if r['split']==rowsplit]
        for cls in ('chair','sofa','toilet'):
            counts=Counter(f['gold'][cls] for r in rr for f in r['frames'])
            found=sum(any(f['gold'][cls]=='positive' for f in r['frames']) for r in rr)
            result['source'][part].setdefault('per_class',{})[cls]={'frame_gold':dict(counts),'visits_with_any_positive':found}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--cache',type=Path,default=Path('/tmp/semantic-arkit-frames'));p.add_argument('--geometry-dir',type=Path,default=Path('/tmp'))
    a=p.parse_args();print(json.dumps(main(a.study,a.cache,a.geometry_dir),indent=2,sort_keys=True))
