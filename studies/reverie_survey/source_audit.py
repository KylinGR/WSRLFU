"""Reconstruct endpoints, distances and positive evidence using independently parsed author files."""
import argparse
import heapq
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from offline import compute,HERE


def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    a=p.parse_args()
    arr=np.load(HERE/"anonymous_jobs.npz")
    _,replay=compute(arr)
    rows=json.loads((HERE/"episodes.json").read_text())
    cats=json.loads((HERE/"fit.json").read_text())["roster"]
    all_names=set();sites=set();checked=0;witnesses=0;n=0;maxdiff=0.
    for house in rows:
        key=house["building"]
        base=a.root/"tasks"/"REVERIE"/"data"/"BBox"
        raw=json.loads((a.root/"connectivity"/f"{key}_connectivity.json").read_text())
        ids=[r["image_id"] for r in raw]
        pos={r["image_id"]:tuple(r["pose"][i] for i in (3,7,11)) for r in raw if r["included"]}
        edges={}
        for i,o in enumerate(raw):
            x=ids[i]
            if x in pos:
                edges[x]=[(y,math.dist(pos[x],pos[y])) for j,y in enumerate(ids) if y in pos and y!=x and o["unobstructed"][j] and raw[j]["unobstructed"][i]]
        @lru_cache(None)
        def distances(start):
            dst={start:0.};pq=[(0.,start)]
            while pq:
                d,x=heapq.heappop(pq)
                if d>dst[x]:continue
                for y,w in edges[x]:
                    nd=d+w
                    if nd<dst.get(y,math.inf):
                        dst[y]=nd;heapq.heappush(pq,(nd,y))
            return dst
        for item in house["rows"]:
            v=item["nodes"]
            D=np.array([[distances(i)[j] for j in v] for i in v])
            maxdiff=max(maxdiff,np.abs(arr["test_distance"][n]-D).max())
            names_by_vp={}
            for i,vp in enumerate(v[1:4]):
                data=json.loads((base/f"{key}_{vp}.json").read_text())[vp]
                found=set()
                for obj in data.values():
                    for direction,bb in zip(obj["visible_pos"],obj["bbox2d"]):
                        if int(direction) in range(36) and bb[2]>0 and bb[3]>0:
                            found.add(" ".join(obj["name"].lower().split()));break
                bits=sum(1<<k for k in range(4) if cats[k] in found)
                assert bits==arr["test_mask"][n,i]
                names_by_vp[vp]=found;all_names|=found;sites.add((key,vp))
            for policy,rec in item["outcomes"].items():
                m,ans,order=replay[n][policy]
                assert rec["order"]==order and rec["report"]==ans and abs(rec["meters"]-m)<1e-9
                path=[0]+[q+1 for q in order]+[4]
                assert abs(sum(D[x,y] for x,y in zip(path,path[1:]))-rec["meters"])<1e-9
                if ans=="yes":
                    assert len(rec["witness_stations"])==2
                    for label,vp in rec["witness_stations"].items():
                        assert vp in [v[q+1] for q in order] and label in names_by_vp[vp]
                        witnesses+=1
                elif ans=="no":assert len(order)==3
                checked+=1
            n+=1
    assert maxdiff<1e-9
    report=dict(jobs=n,unique_designated_panorama_nodes=len(sites),unique_positive_label_strings=len(all_names),
                matched_policy_executions=checked,verified_positive_name_viewpoint_pairs=witnesses,
                max_distance_discrepancy_m=float(maxdiff),matching_designated_inventories=3*n)
    (HERE/"source_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":main()
