"""Author-mask matching for evaluation and *other-room* validation only."""
from functools import lru_cache
import numpy as np
from rank import load


class Evaluator:
    def __init__(self,root,candidates,allowed):
        self.root=root;self.candidates=candidates;self.allowed=frozenset(allowed)
        self.opened=set()

    @lru_cache(maxsize=40)
    def scene(self,room,visit):
        if room not in self.allowed:
            raise PermissionError("No access to this room's current annotations")
        self.opened.add((room,visit))
        stem=self.root/room/f"scene{visit}"
        records=load(stem.with_suffix(".json"))
        with np.load(stem.with_suffix(".npz")) as f:
            masks=[f[r["key"]] for r in records]
        with np.load(self.candidates/room/f"scene{visit}.npz") as f:
            lookup={k:f[k] for k in ("center","offsets","plane","ix")}
        fields=set(r["name"] for r in records)
        valid=[];nearby=[]
        for j,center in enumerate(lookup["center"]):
            plane=lookup["plane"][j];a,b=lookup["offsets"][j:j+2]
            points=lookup["ix"][a:b]
            matches=set();neighbors=set()
            for r,mask in zip(records,masks):
                if plane!=r["p"] or np.linalg.norm(center-np.asarray(r["xy"]))>.10:continue
                neighbors.add(r["name"])
                # Exact set intersection of sorted unique local PCD indices.
                pos=np.searchsorted(mask,points)
                within=pos<len(mask)
                hit=np.count_nonzero(points[within]==mask[pos[within]])
                if hit*2>=len(points) and hit*10>=len(mask):matches.add(r["name"])
            valid.append(matches);nearby.append(neighbors)
        return fields,valid,nearby

    def state(self,row,proposal):
        fields,valid,near=self.scene(row["room"],row["now"]);name=row["name"]
        has=name in fields
        oracle=any(name in x for x in valid)
        if proposal is None:state="defer"
        elif name in valid[proposal]:state="correct"
        elif valid[proposal]:state="different_name"
        else:state="unverified"
        return state,has,oracle,any(name in x for x in near)
