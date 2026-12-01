"""Make and seal view requests without access to benchmark goal identities or current object labels."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from prepare import orders, pose_member

MODES=("dated","last_positive","latest","union","backtrack","first_tie","landmark","uniform")


def dump(path,data):
    stream=json.dumps(data,separators=(",",":"),sort_keys=True).encode()
    path.write_bytes(gzip.compress(stream,mtime=0) if path.suffix==".gz" else stream)


def compile_bag(folder,dest):
    """Provider builds visibility records before stripping current labels at the actor boundary."""
    graph=json.loads((folder/"graph.json").read_bytes())
    visible=json.loads((folder/"gt_annotations.json").read_bytes())
    cam=json.loads((folder/pose_member(folder.parent.name)).read_bytes())
    poses={int(c["start_frame"]):c["base_position"] for c in cam}
    tags={n["id"]:(n["class_name"],n["prefab_name"]) for n in graph["nodes"]}
    on=defaultdict(set)
    for edge in graph["edges"]:
        if edge["relation_type"]=="ON":
            on[edge["from_id"]].add(edge["to_id"])
    last_id={};last_name={};rel=defaultdict(set);dates=[]
    for row in sorted(visible,key=lambda r:r["frame_idx"]):
        f=int(row["frame_idx"])
        if f not in poses:raise ValueError(f"Missing authored base camera record {folder} {f}")
        ids={n["id"] for n in row["frame_nodes"]}
        for n in row["frame_nodes"]:
            assert tags[n["id"]]==(n["class_name"],n["prefab_name"])
            key=n["id"];name=n["prefab_name"]
            last_id[key]=f
            if not name:continue
            last_name[name]=f
            for support in ids & on[key]:
                rel[(n["class_name"],support)].add(name)
        dates.append(f)
    assert len(dates)==len(set(dates)) and set(dates)<=set(poses)
    data=dict(poses=poses,last_id=last_id,last_name=last_name,
              on={f"{label}|{support}":sorted(v) for (label,support),v in rel.items()})
    dump(dest,data)


def public_job(task):
    q=task["tasks"][0]
    times=task["bag_time_mapping"]; assert [b for b,_ in times]==task["bagnames"]
    assert task["execution_bagname"]==q["bagname_current"]==times[-1][0]
    return dict(goal_class=q["instance_class"], date=tuple(q["temporal_cue_in_mem"]),
                cue=q["spatial_cue_in_mem"], visits=[(tuple(date),bag) for bag,date in times[:-1]],
                current=times[-1][0])


def candidates(query,dates,memory):
    relation,landmark=query["cue"]
    return [(date,set(memory[bag]["on"].get(f"{query['goal_class']}|{landmark}",[])) if relation=="on" else set())
            for date,bag in dates]


def write(mode,snapshots,request_date):
    if mode in ("dated","first_tie"):
        options=next((s for t,s in snapshots if t==request_date),set())
    elif mode=="latest":
        options=snapshots[-1][1] if snapshots else set()
    elif mode=="last_positive":
        options=next((s for _,s in reversed(snapshots) if s),set())
    elif mode=="backtrack":
        options=next((s for t,s in reversed(snapshots) if t<=request_date and s),set())
    elif mode=="union":
        options=set().union(*(s for _,s in snapshots))
    else:
        options=set()
    known=sorted(options)
    chosen=known[0] if len(known)==1 or (mode=="first_tie" and known) else None
    return known,chosen


def ordered_frames(poses,anchor,uniform):
    keyvals=sorted((int(k),np.asarray(v)) for k,v in poses.items())
    if uniform:
        idx=np.round(np.linspace(0,len(keyvals)-1,min(3,len(keyvals)))).astype(int)
        return [keyvals[i][0] for i in idx]
    if anchor is not None:
        keyvals.sort(key=lambda row:(float(np.linalg.norm(row[1]-anchor)),row[0]))
    chosen=[]
    for f,xyz in keyvals:
        if any(np.linalg.norm(xyz-pos)<.75 for _,pos in chosen):continue
        chosen.append((f,xyz))
        if len(chosen)==3:break
    return [f for f,_ in chosen]


def policy(query,history,curposes,memory,mode):
    snap=candidates(query,history,memory)
    options,chosen=write(mode,snap,query["date"])
    if mode=="dated":
        lazy=[item for item in snap if item[0]==query["date"]]
        assert write("dated",lazy,query["date"])==(options,chosen)
    anchor=None; source=None
    for kind,key in (("last_name",chosen),("last_id",str(query["cue"][1]))):
        if key is None:continue
        for date,bag in reversed(history):
            local=memory[bag]
            if key in local[kind]:
                frame=local[kind][key]; anchor=np.asarray(local["poses"][str(frame)])
                source=[date,bag,frame,kind];break
        if anchor is not None:break
    return dict(options=options,chosen=chosen,source=source,
                frames=ordered_frames(curposes,anchor,mode=="uniform"))


def run(work,output):
    full=orders(work/"tasks.zip")
    public={uid:public_job(t) for uid,t in full.items()}
    del full
    bags={b for q in public.values() for _,b in q["visits"]}|{q["current"] for q in public.values()}
    folder=work/"processed"; folder.mkdir(exist_ok=True)
    memory={}
    for bag in sorted(bags):
        p=folder/(bag+".json.gz")
        compile_bag(work/"extracted"/"starbench_data"/bag/"0",p)
        memory[bag]=json.loads(gzip.decompress(p.read_bytes()))
    plans=defaultdict(dict)
    for uid,q in public.items():
        for regime in ("all_preexecution","disjoint_current_tape"):
            hist=[(d,b) for d,b in q["visits"] if regime=="all_preexecution" or b!=q["current"]]
            assert len({t for t,b in hist})==len(hist)
            # The actor receives only prior snapshots and the pose directory on the execution date.
            allowed={b:memory[b] for _,b in hist}
            poses=memory[q["current"]]["poses"]
            plans[regime][uid]=dict(query_class=q["goal_class"],relation=q["cue"][0],current=q["current"],
               lookups=len(hist),unique_tapes=len(allowed),lazy_lookups=sum(t==q["date"] for t,b in hist),
               requested_time_is_current_tape=any(t==q["date"] and b==q["current"] for t,b in q["visits"]),
               reused_current=any(b==q["current"] for t,b in q["visits"]),
               arms={m:policy(q,hist,poses,allowed,m) for m in MODES})
    dump(output,plans)
    print("sealed",sha256(output.read_bytes()).hexdigest(),2*len(public)*len(MODES), "policy/task runs")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work",type=Path);ap.add_argument("output",type=Path)
    a=ap.parse_args();run(a.work,a.output)
