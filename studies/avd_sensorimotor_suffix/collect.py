"""Freeze legal greedy source histories before examining any visibility label."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'avd_recurrent_history'))
from policy import World,RecurrentPolicy
from replay import ROOMS


@torch.inference_mode()
def run(a):
    net=RecurrentPolicy(a.weights,device=a.device)
    tables={}
    for room,targets in ROOMS.items():
        for target in targets:
            w=World(a.data,room,target,a.device)
            encoded=net.encode(w); allowed=w.features[-1]
            # Bind all four exact float32 policy observation tensors to every named source view.
            obs=[t.cpu().numpy() for t in w.features]
            hashes=[sha256(b''.join(x[i].tobytes() for x in obs)).hexdigest() for i in range(len(w.names))]
            routes=[]
            for low in range(0,len(w.names),128):
                ids=np.arange(low,min(low+128,len(w.names)))
                state=None;current=ids.copy();rows=[[] for _ in ids];stopped=set()
                for t in range(17):
                    scores,state=net.step(encoded[current],allowed[current],state)
                    values=scores.cpu().numpy();actions=values.argmax(axis=1)
                    physical=w.successors[current,actions]
                    for i,(p,sign,nxt) in enumerate(zip(current,actions,physical)):
                        if i in stopped:continue
                        rows[i].append([int(p),int(sign),int(nxt)])
                        if sign==0:stopped.add(i)
                    current=np.where(actions==0,current,physical)
                routes.extend(rows)
            assert len(routes)==len(w.names)
            tables[f'{room}/{target}']=dict(names=w.names,observation_tensor_sha256=hashes,
                                            previous_target_slot_present=w.present,routes=routes)
            print(room,target,len(routes),sum(map(len,routes)),flush=True)
    raw=json.dumps(tables,sort_keys=True,separators=(',',':')).encode()
    a.output.write_bytes(gzip.compress(raw,compresslevel=5,mtime=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('data','weights','output'):p.add_argument(n,type=Path)
    p.add_argument('--device',default='cuda');run(p.parse_args())
