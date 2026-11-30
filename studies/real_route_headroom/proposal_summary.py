"""Count which source-verified positives can be localized as proposal constraints are relaxed."""
from collections import Counter
from pathlib import Path
import json
from verify import determined,ORDERS
HERE=Path(__file__).resolve().parent
def run():
    src=json.loads((HERE/'proposal_bits.json').read_bytes());counts=Counter();fields=Counter();ceiling=Counter()
    for signal in src['routes']:
        for z in signal:
            fields[z[0]]+=1;counts[z[0]+'_original_token_'+z[1]]+=1
            if z[0]=='P':
                for i,k in enumerate(src['schema'][2:],2):counts[k]+=z[i]
        for ip,k in enumerate(src['schema'][2:],2):
            sites={v:int(z[0]=='P') for v,z in zip('LRM',signal) if z[0]=='N' or z[0]=='P' and z[ip]}
            ceiling[k]+=sum(determined(q,sites) for q in ORDERS)
    results=dict(registered_routes=len(src['routes']),candidate_fields=len(src['routes'])*3,reference_field_outcomes=dict(fields),per_frame_counts=dict(counts),among_348_jobs_with_perfect_negative_verification=dict(ceiling))
    (HERE/'proposal_results.json').write_text(json.dumps(results,indent=2,sort_keys=True)+'\n');return results
if __name__=='__main__':print(run())
