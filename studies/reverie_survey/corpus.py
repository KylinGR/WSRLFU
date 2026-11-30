import hashlib
import itertools
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

P=Path(__file__).resolve().parent
PIN="d136a307a72b48f66c20382e7b2755c7d012f6c6"
ROSTER="chair table sofa bed lamp plant nightstand bookcase armchair stool desk cabinet mirror picture shelf ottoman door sink toilet bathtub refrigerator television".split()


def split_ids(root, which):
    # Official human tasks and target identifiers do not enter the experiment.
    data=json.loads((root/"tasks"/"REVERIE"/"data"/f"REVERIE_{which}.json").read_text())
    return sorted({row["scan"] for row in data})


class Publisher:
    def __init__(self,root,building):
        self.directory=root/"tasks"/"REVERIE"/"data"/"BBox"
        self.building=building

    @lru_cache(maxsize=1024)
    def at(self,vp):
        p=self.directory/(self.building+"_"+vp+".json")
        if not p.is_file():return None
        try:
            q=json.loads(p.read_text())
            inv=q.get(vp)
            if not isinstance(inv,dict):return None
            out={}
            for obj,record in sorted(inv.items()):
                name=" ".join(record["name"].lower().split())
                views=record["visible_pos"]; boxes=record["bbox2d"]
                if len(views)!=len(boxes) or not name:return None
                for i,bb in zip(views,boxes):
                    if len(bb)!=4 or not 0<=int(i)<36:return None
                    if bb[2]>0 and bb[3]>0:
                        out.setdefault(name,(vp,obj,int(i)))
                        break
            return out
        except (ValueError,TypeError,KeyError,AttributeError):
            return None


class Building:
    def __init__(self,root,name):
        self.name=name
        raw=json.loads((root/"connectivity"/f"{name}_connectivity.json").read_text())
        included=[i for i,r in enumerate(raw) if r["included"]]
        self.ids=[raw[i]["image_id"] for i in included]
        xyz=np.asarray([[raw[i]["pose"][j] for j in (3,7,11)] for i in included])
        adj=np.asarray([raw[i]["unobstructed"] for i in included],dtype=bool)[:,included]
        np.fill_diagonal(adj,False)
        assert np.array_equal(adj,adj.T)
        weights=np.linalg.norm(xyz[:,None,:]-xyz[None,:,:],axis=2)*adj
        self.degree=(weights>0).sum(axis=1)
        self.dist,self.previous=dijkstra(csr_matrix(weights),directed=False,return_predecessors=True)
        self.weights=weights
        self.publish=Publisher(root,name)

    def path(self,st,en):
        nodes=[en]
        while nodes[-1]!=st:
            prev=int(self.previous[st,nodes[-1]])
            assert prev>=0
            nodes.append(prev)
        return nodes[::-1]

    def jobs(self):
        seed=int.from_bytes(hashlib.sha256(("reverie-three-stations-v1:"+self.name).encode()).digest()[:8],"big")
        rng=np.random.default_rng(seed)
        pairs=np.argwhere((self.dist>=4)&(self.dist<=12))
        if not len(pairs):return []
        jobs=[];seen=set()
        for _ in range(6000):
            s,t=map(int,pairs[rng.integers(len(pairs))])
            ds,dt=self.dist[s],self.dist[t]
            eligible=np.flatnonzero((ds>.5)&(dt>.5)&(ds<=16)&(dt<=16)&(ds+dt-self.dist[s,t]>=1))
            if len(eligible)<3:continue
            sta=sorted(map(int,rng.choice(eligible,3,replace=False)),key=lambda n:(ds[n],self.ids[n]))
            if any(self.dist[a,b]<=2 for a,b in itertools.combinations(sta,2)):continue
            seq=(s,*sta,t)
            if seq in seen:continue
            occupied=set(seq);branch=False;clean=True
            for a,b in itertools.permutations(seq,2):
                route=self.path(a,b)
                if occupied.intersection(route[1:-1]):
                    clean=False;break
                branch=branch or any(self.degree[v]>=3 for v in route)
            if not (branch and clean):continue
            jobs.append(seq);seen.add(seq)
            if len(jobs)==24:break
        return jobs


def mask(boxes,roster):
    return 16 if boxes is None else sum(1<<j for j,c in enumerate(roster) if c in boxes)


def fit(root):
    train=split_ids(root,"train")
    tally=Counter();count=0;known=0
    gathered=[];counts={}
    for house in train:
        b=Building(root,house)
        for vp in b.ids:
            inv=b.publish.at(vp);count+=1
            if inv is not None:
                known+=1;tally.update(inv.keys())
        jobs=b.jobs()
        counts[house]=len(jobs)
        gathered.append([[b.publish.at(b.ids[n]) for n in j[1:4]] for j in jobs])
    cats=sorted(ROSTER,key=lambda s:(-tally[s],s))[:4]
    dist=np.zeros((17,17,17))
    for group in gathered:
        if group:
            for obs in group:
                idx=tuple(mask(v,cats) for v in obs)
                dist[idx]+=24./len(group)
    marg=[]
    for role in range(3):
        axes=tuple(i for i in range(3) if i!=role)
        v=dist.sum(axis=axes)+.5
        marg.append(v/v.sum())
    prior=dist+64*np.einsum("i,j,k->ijk",*marg)
    law=prior/prior.sum()
    np.save(P/"law.npy",law)
    fit=dict(commit=PIN,buildings=train,training_counts=counts,training_included_viewpoints=count,
             view_inventories=known,roster=cats,eligible_prevalence={c:tally[c] for c in ROSTER})
    (P/"fit.json").write_text(json.dumps(fit,indent=2)+"\n")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    fit(p.parse_args().root)
