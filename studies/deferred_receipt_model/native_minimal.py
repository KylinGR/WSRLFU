"""Replay the model-query policy on the purchased camera callbacks actually recorded."""
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image
from planner import LazySource,signed_update
from domains import native,STUDIES
from query_order import best_worst,next_cell

HERE=Path(__file__).resolve().parent
def certify(graph,st):
    start=len(st.cells_read)
    while True:
        value,k=best_worst(graph,*st.interval())
        if value<=1.e-9:
            return graph[-1][k].name,st.cells_read[start:]
        st.request(next_cell(graph,st))

def main():
    graph,cells,_=native();output={}
    for prior in [.5,.875]:
        store=LazySource([1-prior,prior],cells,[0.,0.],[90.,90.])
        root,initial=certify(graph,store);batch={}
        for s in [0,1]:
            cache=deepcopy(store);route,opened=certify(graph[:s+1],cache)
            batch[s]={'route':route,'additional':opened,'seen':cache.cells_read}
        counts=Counter();cold=0;signature=[]
        for i,g,c in product(range(36),range(2),range(2)):
            folder=STUDIES/'live_contract_choice/raw'/f'{i:03}_{g}_{c}'/'signed'
            raw=json.loads((folder/'episode.json').read_bytes())
            log=iter(raw['call_log']);first=next(log);assert first['stage']=='front' and first['act']==root
            rec={r['kind']:r for r in raw['receipts']}
            memory={'empty_berth':rec['initial']['raw_sha']}
            side=next(log);assert side['stage']=='side' and side['purchased']
            plan=batch[side['symbol']]
            assert 's_'+side['act']==plan['route']
            counts['open' if side['symbol'] else 'closed']+=1
            assert 'identity' not in memory and 'cargo' not in memory
            end=next(log);receipt=rec['cargo']
            assert end['stage']=='terminal' and receipt['turned'] and end['symbol']>=0
            output_hash=hashlib.sha256(np.asarray(Image.open(folder/'cargo.png').convert('RGB')).tobytes()).hexdigest()
            signed_update(memory,end['symbol'],receipt['raw_sha'],True)
            counts['signed']+=int(output_hash==memory['cargo'][1] and memory['cargo'][0]==end['act']==c and
                                  receipt['source_pixels'][c]>=20 and abs(receipt['rail'])<.10 and raw['completed'])
            counts['signed_class_'+str(c)]+=int(memory['cargo'][0]==c)
            cold+=len(initial)+len(plan['additional'])
            signature.append([i,g,c,side['symbol'],memory['cargo'][0],memory['cargo'][1]])
        output[str(prior)]={'root':root,'rows_at_front':initial,'by_purchased_side':batch,'dispatches':144,
                            'counts':dict(counts),'cell_reads_per_cold_dispatch':cold/144,
                            'all_observed_model_cells_if_reused_across_dispatches':len(set(tuple(x) for b in batch.values() for x in b['seen'])),
                            'ordered_signature_attestation_sha256':hashlib.sha256(json.dumps(signature,separators=(',',':')).encode()).hexdigest()}
    (HERE/'native_minimal.json').write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
