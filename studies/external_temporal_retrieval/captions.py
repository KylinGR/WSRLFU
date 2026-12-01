"""Time-filtered lexical retrieval over the original published visual-language descriptions."""
import argparse
from collections import Counter,defaultdict
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np

from actor import ordered_frames,dump
from prepare import orders,pose_member
from score import decode_views

STOP=set(("a an and are as at be been before bring by can could day days do find for from get had has have here i in into "
          "is it last locate me morning afternoon night noon monday tuesday wednesday thursday friday saturday sunday "
          "my of on one or over please previous recently retrieve that the then there this those to was week were "
          "which will with would yesterday you your").split())
TOKEN=re.compile(r"[a-z0-9]+")
MODES=("dated","timeless","newest","date_only","uniform")


def tokens(s):
    return [w for w in TOKEN.findall(s.lower()) if w not in STOP]


def documents(work,bags):
    data={}
    for b in sorted(bags):
        t=json.loads((work/"extracted"/"starbench_data"/b/"0"/pose_member(b)).read_bytes())
        docs=[]
        for r in sorted(t,key=lambda r:int(r["start_frame"])):
            tok=tokens(r["base_caption"])
            docs.append((int(r["start_frame"]),r["base_position"],len(tok),Counter(tok)))
        data[b]=docs
    return data


def actor(q,hist,docs,poses):
    words=set(tokens(q["text"]))|set(tokens(q["cls"]))
    corpus=[(date,b,f,xyz,length,ct) for date,b in hist for f,xyz,length,ct in docs[b]]
    n=len(corpus)
    avg=(sum(x[4] for x in corpus)/n if corpus else 1)
    idf={w:math.log1p((n-sum(w in r[5] for r in corpus)+.5)/(sum(w in r[5] for r in corpus)+.5))
         for w in sorted(words)} if corpus else {}
    candidates=[]
    for date,b,f,xyz,length,ct in corpus:
        norm=1.2*(.25+.75*length/avg)
        score=sum(weight*(ct[w]*2.2)/(ct[w]+norm) for w,weight in idf.items() if ct[w])
        candidates.append((score,date,-f,b,xyz))
    arms={}
    choices={"timeless":candidates,"dated":[x for x in candidates if x[1]==q["date"]],
             "newest":[x for x in candidates if hist and x[1]==hist[-1][0]]}
    for mode in MODES:
        if mode=="uniform":
            item=None
        elif mode=="date_only":
            item=max(choices["dated"],key=lambda x:x[2],default=None)
        else:
            item=max(choices[mode],key=lambda x:x[:3],default=None)
        xyz=np.array(item[4]) if item else None
        arms[mode]=dict(source=[item[1],item[3],-item[2]] if item else None,
                        frames=ordered_frames(poses,xyz,mode=="uniform"))
    return arms


def seal(work,out):
    tasks=orders(work/"tasks.zip")
    # Keep current goal-answer and spatial-cue metadata outside the actor interface.
    queries={uid:dict(text=t["tasks"][0]["task"],cls=t["tasks"][0]["instance_class"],
                date=tuple(t["tasks"][0]["temporal_cue_in_mem"]),
                visits=[(tuple(ts),b) for b,ts in t["bag_time_mapping"]]) for uid,t in tasks.items()}
    del tasks
    corpus=documents(work,{b for q in queries.values() for _,b in q["visits"]})
    result=defaultdict(dict)
    for uid,q in queries.items():
        _,curr=q["visits"][-1]
        poses={str(r[0]):r[1] for r in corpus[curr]}
        for key in ("all_preexecution","disjoint_current_tape"):
            hist=[(ts,b) for ts,b in q["visits"][:-1] if key=="all_preexecution" or b!=curr]
            visible={b:corpus[b] for _,b in hist}
            result[key][uid]=dict(current=curr,query_class=q["cls"],
                fallback_visits=sum(pose_member(b).startswith("caption_gpt4o") for _,b in hist),
                fallback_queried_date=any(pose_member(b).startswith("caption_gpt4o") and ts==q["date"] for ts,b in hist),
                arms=actor(q,hist,visible,poses))
    dump(out,result);print("caption decisions frozen",sha256(out.read_bytes()).hexdigest(),flush=True)


def evaluate(work,seal_path,out):
    plans=json.loads(gzip.decompress(seal_path.read_bytes()));tasks=orders(work/"tasks.zip")
    visible,full,n,sha,missing=decode_views(work,plans);totals={}
    for regime,items in plans.items():
        groups=defaultdict(lambda:defaultdict(Counter));pairs=defaultdict(Counter)
        for uid,t in items.items():
            q=tasks[uid]["tasks"][0];target=q["instance_name"];cls=t["query_class"]
            relation=q["spatial_cue_in_mem"][0];bag=t["current"];by={}
            for arm,plan in t["arms"].items():
                signed=None; hit=False;first=plan["frames"][0];spent=[];ambiguous=False
                full_coverage=any(target in visible[bag,f].get(cls,set()) for f in plan["frames"])
                for f in plan["frames"]:
                    spent.append(f);cands=visible[bag,f].get(cls,set());hit|=target in cands
                    ambiguous|=len(cands)>1
                    if len(cands)==1:
                        signed=next(iter(cands));break
                by[arm]=(first,set(spent),signed==target,hit)
                c=Counter(orders=1,paid=len(spent),verified=signed==target,wrong=signed is not None and signed!=target,
                          open=signed is None,observed_target=hit,coverage_full_three=full_coverage,
                          ambiguous_observation=ambiguous,no_memory_source=plan["source"] is None,
                          missing_annotation_purchases=sum((bag,f) in missing for f in spent),
                          mixed_captioner_history_jobs=t["fallback_visits"]>0,mixed_captioner_visits=t["fallback_visits"],
                          fallback_requested_date=t["fallback_queried_date"])
                for k in ("all",relation):groups[k][arm].update(c)
            a=by["dated"]
            for arm,b in by.items():
                c=pairs[arm];c["first_changed"]+=a[0]!=b[0];c["surfaces_changed"]+=a[1]!=b[1]
                c["dated_only_verified"]+=a[2] and not b[2];c["other_only_verified"]+=b[2] and not a[2]
                c["dated_only_covered"]+=a[3] and not b[3];c["other_only_covered"]+=b[3] and not a[3]
        totals[regime]=dict(groups=groups,paired_against_dated=pairs)
    output=dict(policies=totals,source_images=n,source_masks=n,missing_frame_annotations=len(missing),
                frame_manifest_sha256=sha,plans_sha256=sha256(seal_path.read_bytes()).hexdigest())
    out.write_text(json.dumps(output,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["seal","score"]);p.add_argument("work",type=Path)
    p.add_argument("plans",type=Path);p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.mode=="seal":seal(a.work,a.plans)
    else:evaluate(a.work,a.plans,a.out)
