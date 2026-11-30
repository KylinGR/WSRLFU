"""Independent connected-level, native graph distance, category and sensing checks."""
import argparse
from collections import Counter,deque
from functools import lru_cache
import heapq
import json
import math
from pathlib import Path

import numpy as np
from offline import possible_labels

P=Path(__file__).resolve().parent


def hull_area(points):
    coords=sorted(set(points))
    if len(coords)<3:return 0.
    def cross(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def half(points):
        h=[]
        for p in points:
            while len(h)>=2 and cross(h[-2],h[-1],p)<=0:h.pop()
            h.append(p)
        return h[:-1]
    hull=half(coords)+half(coords[::-1])
    return abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(hull,hull[1:]+hull[:1])))/2.


def build_bands(rows,adj,halfwidth):
    z=[float(r["pose"][11]-r["height"]) for r in rows]
    xy=[(float(r["pose"][3]),float(r["pose"][7])) for r in rows]
    good=[i for i,r in enumerate(rows) if 0<r["height"]<=3 and math.isfinite(z[i])]
    cache={}
    for c in sorted({z[i] for i in good}):
        left={i for i in good if abs(z[i]-c)<=halfwidth}
        while left:
            start=left.pop();q=deque([start]);group=[start]
            while q:
                i=q.popleft()
                others=[v for v,_ in adj[i] if v in left and abs(z[i]-z[v])<=min(2*halfwidth,.30)]
                for v in others:
                    q.append(v);left.remove(v);group.append(v)
            if len(group)<5:continue
            key=tuple(sorted(group))
            if key in cache:continue
            med=float(np.median([z[v] for v in key]));hull=hull_area([xy[v] for v in key])
            span=max(math.dist(xy[i],xy[j]) for i in key for j in key)
            if hull>=3 and span>=4 and max(abs(z[v]-med) for v in key)<=halfwidth:cache[key]=med
    kept=[]
    for g,c in sorted(cache.items(),key=lambda kv:(-len(kv[0]),kv[1],kv[0])):
        if all(abs(c-o[0])>=1 for o in kept):kept.append((c,g))
    return sorted(kept),z


def main():
    pa=argparse.ArgumentParser();pa.add_argument("root",type=Path)
    raw=pa.parse_args().root
    summary={}
    for split in ("train","val_unseen","test"):
        houses=json.loads((P/f"{split}_jobs.json").read_text())
        agg=Counter();max_gap=0.;example=None
        for h in houses:
            name=h["house"]
            ori=json.loads((raw/"connectivity"/f"{name}_connectivity.json").read_text())
            inc=[i for i,x in enumerate(ori) if x["included"]]
            rows=[ori[i] for i in inc];ids=[x["image_id"] for x in rows]
            pos=[tuple(x["pose"][k] for k in (3,7,11)) for x in rows]
            edges=[[(j,math.dist(pos[i],pos[j])) for j,src in enumerate(inc)
                    if i!=j and r["unobstructed"][src] and ori[src]["unobstructed"][inc[i]]] for i,r in enumerate(rows)]
            bands,z=build_bands(rows,edges,.15)
            assert [len(g) for _,g in bands]==[g["support"] for g in h["plateaus"]]
            assert np.allclose([c for c,_ in bands],[g["elevation"] for g in h["plateaus"]])
            agg["registered_buildings_checked"]+=1
            if h["jobs"]:agg["eligible_buildings"]+=1
            @lru_cache(None)
            def distance(s):
                dist={s:0};queue=[(0,s)]
                while queue:
                    d,i=heapq.heappop(queue)
                    if d>dist[i]:continue
                    for j,w in edges[i]:
                        if d+w<dist.get(j,math.inf):
                            dist[j]=d+w;heapq.heappush(queue,(d+w,j))
                return dist
            for job,case in enumerate(h["cases"]):
                nodes=[ids.index(v) for v in case["nodes"]]
                a,b,c=nodes
                assert np.max(abs(np.array([z[v] for v in nodes])-case["elevations"]))<1e-9
                medians=[]
                for v in nodes:
                    group=next((m for m,g in bands if v in g),None);assert group is not None
                    medians.append(group)
                assert all(1.8<=v-u<=5 for u,v in zip(medians,medians[1:]))
                ordinary=distance(a)[b]+distance(b)[c]
                roundtrip=2*distance(a)[c]
                max_gap=max(max_gap,abs(ordinary-case["common"]),abs(roundtrip-2*case["origin_terminal_geodesic"]))
                bits=[]
                for node in nodes:
                    vp=ids[node];path=raw/"tasks"/"REVERIE"/"data"/"BBox"/f"{name}_{vp}.json"
                    inventory=json.loads(path.read_text())[vp]
                    has=any(" ".join(obj["name"].lower().split())=="chair" and any(0<=int(k)<36 and bx[2]>0 and bx[3]>0 for k,bx in zip(obj["visible_pos"],obj["bbox2d"])) for obj in inventory.values())
                    bits.append(int(has))
                agg["native_station_inventories_checked"]+=3
                for cell,schedules in case["schedules"].items():
                    org=0 if cell.startswith("up_") else 2
                    priority=(0,1,2) if cell.endswith("_lowest") else (2,1,0)
                    sv=bits.copy();sv[org]=-1
                    must=len(possible_labels(sv,priority))>1
                    true=next((i for i in priority if bits[i]),3);expected=("low","middle","high","none")[true]
                    for tag in ("early","defer"):
                        rec=schedules[tag]
                        assert rec["answer"]==expected
                        revisit=(tag=="defer" and must)
                        assert rec["revisit"]==revisit
                        assert np.isclose(rec["optional_meters"],roundtrip if revisit else 0)
                        assert rec["optional_reads"]==int(revisit or tag=="early")
                        perm=[org,1,2-org] if tag=="early" else [1,2-org]+([org] if must else [])
                        assert rec["visited"]==perm
                        agg["buy_or_pass_paths_checked"]+=1
                if example is None and (not case["schedules"]["up_highest"]["defer"]["revisit"] or not case["schedules"]["down_lowest"]["defer"]["revisit"]):
                    example=dict(house=name,job=job,elevations=case["elevations"],marked=bits,
                                required_tour_m=ordinary,origin_roundtrip_m=roundtrip)
        assert max_gap<1e-9
        summary[split]=dict(**agg,max_distance_error_m=max_gap,first_registered_differentiating_example=example)
    (P/"source_audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__":main()
