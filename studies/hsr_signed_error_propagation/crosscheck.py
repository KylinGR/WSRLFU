"""Check denominator and grades using the independently pre-extracted mask tables."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'hsr_closed_loop_reader'))
from score import Scorer, signature


def main(a):
    data=json.loads(gzip.decompress(a.original.read_bytes()))
    scorer=Scorer(a.visual)
    translate={'different_name':'wrong','unknown_witnessed':'open_witnessed','unknown_unwitnessed':'open_unwitnessed'}
    def grade(room,date,n):
        r=scorer.adjudicate(room,date['visit'],n,date['rows'][n])[0]
        return translate.get(r,r)
    summary=defaultdict(Counter);firsts=Counter();grants=Counter();reports=Counter()
    for intervention in data['variants']:
        n,lag=intervention['skip'];base=data['runs'][intervention['baseline']]['episode']
        b=base['dates'][lag];w=intervention['episode']['dates'][lag];room=base['room']
        old=grade(room,base['dates'][lag-1],n)
        summary[old][f'{grade(room,b,n)} -> {grade(room,w,n)}']+=1
        firsts[old]+=b['rows'][n]['asked'][:1]!=w['rows'][n]['asked'][:1]
        grants[old]+=set(b['opened'])!=set(w['opened'])
        reports[old]+=signature(b['rows'][n])!=signature(w['rows'][n])
    checks=dict(writes=len(data['variants']),transitions=summary,firsts=firsts,grants=grants,reports=reports)
    if a.results is not None:
        scored=json.loads(a.results.read_bytes())
        for ty,x in summary.items():
            row=scored['single_writes'][ty]['without']
            assert row['transitions']==x and row['next']['report']==reports[ty]
            assert row['next']['grants']==grants[ty] and row['next']['first']==firsts[ty]
        gatecounts={}
        runs=json.loads(gzip.decompress(a.gates.read_bytes()))['gates']
        for mode in sorted(next(iter(runs.values()))):
            follow=Counter();elig=Counter();paid=Counter();dated=defaultdict(set)
            for arms in runs.values():
                ep=arms[mode];room=ep['room']
                for i,day in enumerate(ep['dates']):
                    if i:
                        paid['scans']+=sum(len(r['actual']) for r in day['rounds'])
                        paid['pcd_bytes']+=sum(sum(s['pcd_bytes'] for s in r['actual']) for r in day['rounds'])
                    for n,r in day['rows'].items():
                        s=grade(room,day,n)
                        if i:
                            follow[s]+=1
                            dated[(room,day['visit'],n)].add(s)
                        if i<2 and r['pick'] is not None:
                            action='retained' if r['wrote'] else 'deferred'
                            elig[f'{s} {action}']+=1
            arm=scored['gate_policies'][mode]
            assert follow==arm['followup'] and elig==arm['eligible_write_grades']
            assert all(v==arm['totals'][k] for k,v in paid.items())
            gatecounts[mode]=dict(followup=follow,eligible=elig,acquisitions=paid,distinct_target_dates=len(dated),
                                 distinct_target_dates_with_grade=Counter(g for grades in dated.values() for g in grades),
                                 target_dates_with_different_grades_across_contexts=sum(len(grades)>1 for grades in dated.values()))
        checks['gates']=gatecounts
    a.out.write_text(json.dumps(checks,sort_keys=True,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('original','visual','out'):p.add_argument(k,type=Path)
    p.add_argument('--gates',type=Path);p.add_argument('--results',type=Path)
    main(p.parse_args())
