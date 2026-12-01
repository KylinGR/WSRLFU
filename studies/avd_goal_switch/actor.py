"""Run both native target-switch interfaces and seal the physical paths before adjudication."""
import argparse
from collections import Counter,defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"avd_recurrent_history"))
from policy import World, RecurrentPolicy
from official_jobs import jobs as familiar
sys.path.insert(0,str(ROOT/"avd_recurrent_transfer"))
from collect import catalog

def load(p):return json.loads(gzip.decompress(p.read_bytes()))
def seal(p,x):p.write_bytes(gzip.compress(json.dumps(x,sort_keys=True,separators=(",",":")).encode(),mtime=0))

def original(a,room,target,w,jobs,fdata):
    if a.cohort=="familiar":
        r=fdata[room+"/"+str(target)]
        assert r["names"]==w.names and r["present"]==w.present
        pools={(int(cur),bool(bit)):list(prev) for cur,bit,prev in r["membership"]}
        raw={}
        for idx,steps in r["paths"].items():
            tape=[]
            for fr,act,dst in steps:
                tape.append([fr,act,dst])
                if act==0:break
            raw[int(idx)]=tape
    else:
        k=room+"-"+str(target)
        m=np.load(a.reference/(k+".npy"),allow_pickle=False)
        r=fdata[k]
        assert r["names"]==w.names and r["initial_proposal_available"]==w.present and sha256(m.tobytes()).hexdigest()==r["action_table_sha256"]
        raw={};pools=defaultdict(list)
        for idx,line in enumerate(m):
            fr=idx;tape=[]
            for val in line:
                if val<0:break
                act=int(val);dst=int(w.successors[fr,act]);tape.append([fr,act,dst])
                if act==0:break
                fr=dst
            raw[idx]=tape;dst=tape[0][2]
            if dst>=0 and dst!=idx:pools[dst,w.present[idx]].append(idx)
    nominated=defaultdict(list);screen=Counter()
    for suite,idx,name in jobs:
        old=w.index[name];first=raw[old][0][2];screen["offered"]+=1
        if first<0 or first==old:screen["no_first_displacement"]+=1;continue
        group=pools[first,w.present[old]]
        if len(group)<2:screen["identified_predecessor"]+=1;continue
        nxt={raw[o][1][2] for o in group}
        if len(nxt)>1:screen["old_next_already_divergent"]+=1;continue
        screen["eligible"]+=1
        nominated[tuple(sorted(group))].append((suite,idx,old))
    return raw,nominated,screen

@torch.inference_mode()
def policy_suffix(net,new,origins,arrivals,state=None):
    enc,legal,succ=new
    result={}
    for lo in range(0,len(origins),128):
        ids=np.array(origins[lo:lo+128]);cur=np.array([arrivals[o] for o in ids])
        st=None if state is None else [(c[ids],h[ids]) for c,h in state]
        for j in ids:result[int(j)]=[]
        for t in range(124):
            q,st=net.step(enc[cur],legal[cur],st);acts=q.argmax(1).cpu().numpy()
            dst=succ[cur,acts]
            for o,fr,act,k in zip(ids,cur,acts,dst):result[int(o)].append([int(fr),int(act),int(k)])
            active=acts!=0
            if not np.any(active):break
            ids=ids[active];cur=dst[active];st=[(c[active],h[active]) for c,h in st]
    return result

@torch.inference_mode()
def run(a):
    jobs=familiar(a.repo) if a.cohort=="familiar" else catalog(a.repo)[0]
    ref=load(a.reference) if a.cohort=="familiar" else json.loads((a.reference/"index.json").read_bytes())
    net=RecurrentPolicy(a.weights,a.device)
    cells={};screen={};src={}
    for room in sorted({k[0] for k in jobs}):
        encoded={};features={};precedents={};states={};names=None
        for target in sorted(t for s,t in jobs if s==room):
            w=World(a.actor,room,target,a.device)
            assert all("bounding_boxes" not in v for v in w.rows.values())
            assert names is None or w.names==names
            names=w.names
            e=net.encode(w);legal=w.features[-1];encoded[target]=(e,legal,w.successors)
            raw,pools,counts=original(a,room,target,w,jobs[room,target],ref)
            ids=sorted({o for p in pools for o in p})
            st_all=None
            scores,st_all=net.step(e,legal)
            first=scores.argmax(1).cpu().numpy()
            assert all(first[j]==raw[j][0][1] for j in ids)
            features[target]=dict(names=names,pools=pools,ids=ids)
            states[target]=st_all
            precedents[target]={k:raw[k] for k in ids}
            screen[room+"/"+str(target)]=counts
        for old,data in features.items():
            oldtapes=precedents[old];origins=data["ids"];pools=data["pools"]
            arrivals={o:oldtapes[o][0][2] for o in origins}
            src[room+"/"+str(old)]=dict(names=names,paths=oldtapes)
            for new,observations in encoded.items():
                if old==new:continue
                carry=policy_suffix(net,observations,origins,arrivals,states[old])
                cur=sorted(set(arrivals.values()))
                reset=policy_suffix(net,observations,cur,{n:n for n in cur})
                cells[f"{room}/{old}/{new}"]=dict(groups=[dict(origins=list(ords),jobs=rows) for ords,rows in pools.items()],carry=carry,reset=reset)
                print(a.cohort,room,old,new,sum(map(len,pools.values())),len(pools),flush=True)
    seal(a.out,dict(cohort=a.cohort,screen=screen,cells=cells,original=src))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cohort",choices=("familiar","unfamiliar"))
    for k in ("repo","actor","weights","reference","out"):p.add_argument(k,type=Path)
    p.add_argument("--device",default="cuda");run(p.parse_args())
