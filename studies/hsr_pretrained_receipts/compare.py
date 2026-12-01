"""Nested held-out ranking and post-seal native verification of frozen DINOv2 proposals."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"hsr_visual_witness"))
from rank import choose,matrix,minimum
from decide import fit
from verification import Evaluator


def read(path):
    return json.loads(path.read_bytes())


class Provider:
    def __init__(self, visual, encoded):
        self.visual=visual
        self.encoded=encoded

    @lru_cache(maxsize=None)
    def cards_on_date(self,room,visit):
        meta=read(self.visual/"evaluation"/room/f"scene{visit}.json")
        with np.load(self.encoded/"cards"/room/f"scene{visit}.npz") as f:
            embeddings=f["emb"]
        assert len(meta)==len(embeddings)
        return [(m,e) for m,e in zip(meta,embeddings)]

    def gallery(self,rooms):
        names=[];vectors=[];manual=[]
        for r in rooms:
            mx=sorted((self.encoded/"cards"/r).glob("scene*.npz"),key=lambda x:int(x.stem[5:]))
            for p in mx:
                for m,f in self.cards_on_date(r,int(p.stem[5:])):
                    names.append(m["name"]);vectors.append(f)
            manual.extend(read(self.visual/"library"/f"{r}.json"))
        return np.asarray(names),np.asarray(vectors),manual

    @lru_cache(maxsize=64)
    def candidates(self,room,visit):
        with np.load(self.visual/"candidates"/room/f"scene{visit}.npz") as f:
            features={n:f[n] for n in ("center","hist","shape")}
        with np.load(self.encoded/"proposals"/room/f"scene{visit}.npz") as f:
            deep=f["emb"]
        assert len(deep)==len(features["center"])
        return features,deep

    def rank_room(self,room,gallery_rooms):
        assert room not in gallery_rooms
        names,vectors,cards=self.gallery(gallery_rooms)
        shallow_names=np.array([c["name"] for c in cards]);records=[]
        for f in sorted((self.visual/"dispatch"/room).glob("*.json")):
            old,now=map(int,f.stem.split("_"))
            feat,deep=self.candidates(room,now)
            old_sources=self.cards_on_date(room,old)
            gallery_visual=np.sqrt(np.maximum(0,1-np.clip(deep@vectors.T,-1,1)))
            gallery_manual=matrix(feat,cards)[2]
            for ticket in read(f):
                name=ticket["name"]
                matching=[x for m,x in old_sources if m["name"]==name and m["p"]==ticket["plane"] and np.allclose(m["xy"],ticket["xy"],rtol=0,atol=1e-8)]
                assert len(matching)==1
                old_d=np.sqrt(np.maximum(0,1-np.clip(deep@matching[0],-1,1)))
                positive=np.minimum(old_d,minimum(gallery_visual,names==name))
                negative=minimum(gallery_visual,names!=name)
                deep_score=positive+.30*np.maximum(0,.15-(negative-positive))
                old_h=matrix(feat,[ticket])[2][:,0]
                ph=np.minimum(old_h,minimum(gallery_manual,shallow_names==name))
                nh=minimum(gallery_manual,shallow_names!=name)
                h=ph+.30*np.maximum(0,.15-(nh-ph))
                methods={"prior_dino":old_d,"gallery_dino":deep_score,"fusion":.5*(deep_score+h),"handcrafted_control":h}
                records.append(dict(room=room,old=old,now=now,name=name,picks={k:choose(v,feat["center"]) for k,v in methods.items()}))
        return records


def seal(visual,enc,out):
    data=Provider(visual,enc);rooms=sorted(p.name for p in (visual/"dispatch").iterdir() if p.is_dir())
    out.mkdir(exist_ok=True,parents=True)
    for outer in rooms:
        valid=Evaluator(visual/"evaluation",visual/"candidates",set(rooms)-{outer})
        calibrate=defaultdict(list)
        for r in sorted(set(rooms)-{outer}):
            for case in data.rank_room(r,sorted(set(rooms)-{outer,r})):
                for method,choice in case["picks"].items():
                    if choice is not None:
                        calibrate[method].append((choice[2],valid.state(case,choice[0])[0]=="correct"))
        cuts={m:{str(p):fit(v,p) for p in (.8,.9)} for m,v in calibrate.items()}
        held=data.rank_room(outer,sorted(set(rooms)-{outer}))
        original=read(visual/"sealed_decisions"/f"{outer}.json")
        assert cuts["handcrafted_control"]==original["cutoffs"]["fused"]
        matches=[(d["old"],d["now"],d["name"]) for d in held]
        assert matches==[(d["old"],d["now"],d["name"]) for d in original["signed"]]
        for case in held:
            case["choices"]={}
        for m in cuts:
            for goal,cutoff in cuts[m].items():
                count=sum(d["decisions"][f"fused_{goal}"] is not None for d in original["signed"])
                ranked=sorted((d["picks"][m][2],i) for i,d in enumerate(held) if d["picks"][m] is not None)
                eligible={i for _,i in ranked[:count]}
                for i,row in enumerate(held):
                    pick=row["picks"][m]
                    for typ,on in (("operating",pick is not None and cutoff is not None and pick[2]<=cutoff),("budget",i in eligible)):
                        row["choices"][f"{m}/{goal}/{typ}"]=pick[0] if on else None
        for row in held:del row["picks"]
        (out/f"{outer}.json").write_text(json.dumps(dict(cuts=cuts,held=held),sort_keys=True,indent=1)+"\n")


def evaluate(visual,seals,dest):
    rooms=sorted(p.name for p in (visual/"dispatch").iterdir() if p.is_dir())
    evaluator=Evaluator(visual/"evaluation",visual/"candidates",rooms)
    all_scores=defaultdict(Counter); by=defaultdict(lambda:defaultdict(Counter)); hashfiles={}
    for r in rooms:
        p=seals/f"{r}.json";hashfiles[r]=sha256(p.read_bytes()).hexdigest()
        for row in read(p)["held"]:
            for m,idx in row["choices"].items():
                verdict=evaluator.state(row,idx)[0]
                all_scores[m][verdict]+=1;by[r][m][verdict]+=1
    assert all(sum(row.values())==169 for row in all_scores.values())
    output=dict(native_results=all_scores,by_room=by,sealed_decision_sha256=hashfiles)
    dest.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
    for mode,counts in sorted(all_scores.items()):print(mode,dict(counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);g=p.add_subparsers(required=True)
    a=g.add_parser("seal");a.set_defaults(action=seal)
    for n in ("visual","encoded","out"):a.add_argument(n,type=Path)
    b=g.add_parser("evaluate");b.set_defaults(action=evaluate)
    for n in ("visual","sealed","out"):b.add_argument(n,type=Path)
    args=vars(p.parse_args());fn=args.pop("action");fn(*args.values())
