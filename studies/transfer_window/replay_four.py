"""Reintegrate the first four main-figure branches in a clean process; no archived image or trajectory is used as input."""
from pathlib import Path
import json,tempfile
import numpy as np
from apparatus import HERE,Window,layout
from trial_lock import verify
def main():
    verify('test');s=Window();out=[]
    with tempfile.TemporaryDirectory() as td:
        for i,l,k in [(0,0,'wait'),(0,0,'descend'),(1,1,'descend'),(1,1,'late')]:
            d=HERE/'test_raw'/f'{i:03}'/f's{l}c1'/k;r=json.loads((d/'episode.json').read_bytes())
            fresh,tr=s.run(layout('test',i,1,l),lambda f,u:k,Path(td)/f'{i}{l}{k}')
            trajectory_equal=np.array_equal(tr,np.load(d/'motion.npz',allow_pickle=False)['track'])
            assert trajectory_equal and all(fresh[q]==r[q] for q in ('elapsed','action','prediction','completed')) and [q['f'] for q in fresh['receipts']]==[q['f'] for q in r['receipts']]
            out.append(dict(layout=i,action=k,track_match=bool(trajectory_equal),image_hashes_equal=[a['raw_sha']==b['raw_sha'] for a,b in zip(fresh['receipts'],r['receipts'])]))
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
