"""Select routes using only estimated floor heights and official navigation edges."""
import hashlib
import itertools
from pathlib import Path
import sys
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist

P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/"reverie_survey"))
from corpus import Building


def plateaus(building,source,halfwidth=.15,gap_min=1.8):
    by_id={v["image_id"]:v for v in source}
    data=[by_id[s] for s in building.ids]
    xyz=np.array([[a["pose"][k] for k in (3,7,11)] for a in data])
    height=np.array([a["height"] for a in data],float)
    z=xyz[:,2]-height
    finite=np.isfinite(z)&(height>0)&(height<=3)
    edges=(building.weights>0)&(np.abs(z[:,None]-z[None,:])<=min(2*halfwidth,.30))
    candidates={}
    for med in sorted(set(z[finite])):
        ix=np.flatnonzero(finite&(abs(z-med)<=halfwidth))
        if len(ix)<5:continue
        _,cc=connected_components(csr_matrix(edges[np.ix_(ix,ix)]),directed=False)
        for cid in np.unique(cc):
            g=tuple(ix[cc==cid])
            if len(g)<5 or g in candidates:continue
            xy=xyz[list(g),:2]
            if pdist(xy).max()<4.:continue
            try:area=ConvexHull(xy).volume
            except QhullError:continue
            if area<3.:continue
            center=float(np.median(z[list(g)]))
            if np.max(np.abs(z[list(g)]-center))>halfwidth:continue
            candidates[g]=center
    selected=[]
    for nodes,c in sorted(candidates.items(),key=lambda x:(-len(x[0]),x[1],x[0])):
        if all(abs(c-other[0])>=1.0 for other in selected):
            selected.append((c,list(nodes)))
    selected.sort()
    bands=[levels for levels in itertools.combinations(range(len(selected)),3)
       if all(gap_min<=selected[y][0]-selected[x][0]<=5. for x,y in zip(levels,levels[1:]))]
    return selected,bands,z


def catalog(root,house,halfwidth=.15,gap_min=1.8):
    g=Building(root,house)
    source=json.loads((root/"connectivity"/f"{house}_connectivity.json").read_text())
    groups,bands,z=plateaus(g,source,halfwidth,gap_min)
    seed=int.from_bytes(hashlib.sha256(("which-floor-reverie-elevation-v1:"+house).encode()).digest()[:8],"big")
    rng=np.random.default_rng(seed);seen=set();jobs=[]
    if bands:
        for _ in range(10000):
            levels=bands[rng.integers(len(bands))]
            trip=tuple(int(rng.choice(groups[k][1])) for k in levels)
            if trip in seen:continue
            a,b,c=trip
            if not np.isfinite(g.dist[a,b]+g.dist[b,c]+g.dist[a,c]):continue
            # Under either route, all three landmark acquisitions retain their announced ordering.
            if any(other in g.path(x,y)[1:-1] for x,y,other in ((a,b,c),(b,a,c),(b,c,a),(c,b,a))):continue
            if any(abs(z[y]-z[x])<gap_min-2*halfwidth for x,y in ((a,b),(b,c))):continue
            seen.add(trip);jobs.append(trip)
            if len(jobs)>=24:break
    return g,groups,jobs,z
