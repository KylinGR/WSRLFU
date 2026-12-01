"""Audit cheap incoming-odometry controls on the 600 original dispatches and the same greedy histories."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def run(a):
    original=read(a.original);wide=read(a.wide)
    original_results={(r['suite'],r['idx']):r for r in read(a.details)['published_driver']}
    counters={name:Counter() for name in ('neither','last_proposal_flag','last_movement','both')}
    for key,case in wide.items():
        oldcase=original[key];assert case['names']==oldcase['names']
        routes={int(i):traj for i,traj in case['paths'].items()}
        assert all(routes[int(i)]==oldtrace for i,oldtrace in oldcase['paths'].items())
        sources={(arrive,flag):pre for arrive,flag,pre in case['membership']}
        for suite,idx,old in case['official']:
            ref=routes[old];arrival=ref[0][2];flag=case['present'][old];command=ref[0][1]
            score=original_results[suite,idx]
            n=score['steps']
            for name,counts in counters.items():
                counts['assigned']+=1
                if arrival==-1 or arrival==old:
                    counts['no_first_displacement']+=1;continue
                counts['eligible_nonzero_displacement']+=1
                if name in ('both','last_proposal_flag'):
                    pre=sources[arrival,flag]
                else:
                    pre=sources.get((arrival,False),[])+sources.get((arrival,True),[])
                if name in ('both','last_movement'):
                    pre=[i for i in pre if routes[i][0][1]==command]
                assert old in pre
                if len(pre)==1:
                    counts['unique_predecessor']+=1
                    counts['unique_success']+=score['stop']=='success'
                    counts['all_actions_without_restore_across_all_eligible']+=1
                    continue
                counts['multiple_predecessors']+=1
                delay=next((step-1 for step in range(1,n) if len({routes[i][step][2] for i in pre})>1),n-1)
                counts['first_decision_available_on_multiple']+=delay>0
                counts['common_prefix_actions_multiple']+=delay
                counts['at_least_two_on_multiple']+=delay>=2
                counts['initial_divergence_multiple']+=delay==0
                counts['restore_before_termination_across_all_eligible']+=delay<n-1
                counts['all_actions_without_restore_across_all_eligible']+=delay==n-1
                counts['all_actions_without_restore_on_multiple']+=delay==n-1
                counts['success_without_restore_on_multiple']+=(delay==n-1 and score['stop']=='success')
                if name=='last_proposal_flag':
                    assert len(pre)==score['compatible_origins'] and delay==score['common_decisions']
    record={'terms':counters,'expanded_raw_trace_sha256':hashlib.sha256(a.wide.read_bytes()).hexdigest(),
            'all_original_target_trajectory_tables_unchanged':True}
    a.out.write_text(json.dumps(record,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('original','wide','details','out'):p.add_argument(key,type=Path)
    run(p.parse_args())
