"""Describe all registered categories, unsupported issuances and multi-step navigation without conditioning on success."""
from collections import Counter
from pathlib import Path
from itertools import product
import argparse,json
from planner import PAIRS, MODES
from service import POLICIES, load_trees

def summarize(groups):
    by_category={p:{'+'.join(pair):Counter() for pair in PAIRS} for p in POLICIES}
    paths={p:Counter() for p in POLICIES}
    for group in groups:
        for pair, mode, policy in product(PAIRS,MODES,POLICIES):
            label='+'.join(pair)
            j=group['jobs']['/'.join((label,mode,policy))]
            c=by_category[policy][label]
            supported=int(j['supported'])
            unsupported=int(j['unsupported'])
            c['assigned']+=1
            c['supported']+=supported
            c['unsupported']+=unsupported
            c['deferred']+=1-supported-unsupported
            paths[policy][str(len(j['path']))]+=1
    fields={}
    for policy,measures in by_category.items():
        fields[policy]={}
        for category,c in measures.items():
            issued=c['supported']+c['unsupported']
            fields[policy][category]={**c,'issued':issued,'unsupported_given_issued':c['unsupported']/issued if issued else None}
    return {'per_pair_across_both_contracts':fields,'number_of_paid_additional_actions':{p:{str(i):v[str(i)] for i in range(4)} for p,v in paths.items()}}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('live',type=Path);p.add_argument('out',type=Path);args=p.parse_args()
    args.out.write_text(json.dumps(summarize(load_trees(args.live)),indent=2)+'\n')
