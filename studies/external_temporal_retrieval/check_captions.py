"""Independently recalculate caption rankings in matrix form and paid-frame report counts."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from captions import tokens,MODES
from prepare import pose_member,orders


def check(work,seal,report):
    jobs=orders(work/"tasks.zip")
    trace=json.loads(gzip.decompress(seal.read_bytes())); expected=json.loads(report.read_bytes())
    assert expected["plans_sha256"]==hashlib.sha256(seal.read_bytes()).hexdigest()
    words=sorted({w for t in jobs.values() for key in ("task","instance_class") for w in tokens(t["tasks"][0][key])})
    index={w:j for j,w in enumerate(words)}; mem={}; n=0
    bags={b for x in jobs.values() for b in x["bagnames"]}
    root=work/"extracted"/"starbench_data"
    for bag in bags:
        stream=json.loads((root/bag/"0"/pose_member(bag)).read_bytes())
        stream.sort(key=lambda x:int(x["start_frame"]))
        lengths=[];tfs=np.zeros((len(stream),len(words)),dtype=np.uint16);frames=[]
        for i,r in enumerate(stream):
            items=tokens(r["base_caption"]);lengths.append(len(items));frames.append(int(r["start_frame"]))
            for w,num in Counter(items).items():
                if w in index:tfs[i,index[w]]=num
        mem[bag]=(np.asarray(lengths),tfs,frames)
    cache={}; rawinfo={}
    for regime,records in trace.items():
        stats=defaultdict(Counter)
        for uid,job in records.items():
            q=jobs[uid]["tasks"][0];klass=q["instance_class"];target=q["instance_name"];now=job["current"]
            hist=[(tuple(t),b) for b,t in jobs[uid]["bag_time_mapping"][:-1] if regime=="all_preexecution" or b!=now]
            vocab=[index[w] for w in sorted(set(tokens(q["task"]))|set(tokens(klass)))]
            values={}
            if hist:
                lengths=np.concatenate([mem[b][0] for dt,b in hist]);freq=np.vstack([mem[b][1][:,vocab] for dt,b in hist])
                df=(freq>0).sum(axis=0); idf=np.log1p((len(lengths)-df+.5)/(df+.5))
                norm=1.2*(.25+.75*lengths/lengths.mean())
                scores=np.sum(idf*(freq.astype(float)*2.2)/(freq+norm[:,None]),axis=1)
                pos=0
                for dt,b in hist:
                    for f in mem[b][2]:
                        values[dt,b,f]=float(scores[pos]);pos+=1
                assert pos==len(scores)
            for mode,arm in job["arms"].items():
                selected=arm["source"]
                if mode=='uniform':
                    assert selected is None
                else:
                    opts=[item for item in values if mode=="timeless" or
                         (mode in ("dated","date_only") and item[0]==tuple(q["temporal_cue_in_mem"])) or
                         (mode=="newest" and hist and item[0]==hist[-1][0])]
                    if selected is None:assert not opts
                    else:
                        received=(tuple(selected[0]),selected[1],selected[2]);assert received in opts
                        if mode=='date_only':
                            assert received[2]==min(x[2] for x in opts)
                        else:
                            peak=max(values[x] for x in opts)
                            assert abs(values[received]-peak)<1e-8
                            tied=[x for x in opts if abs(values[x]-peak)<1e-12]
                            assert received==max(tied,key=lambda x:(x[0],-x[2]))
                n+=1
                if now not in rawinfo:
                    directory=root/now/"0"
                    colors=json.loads((directory/"instance_colors.json").read_bytes())
                    lookup={r["frame_idx"]:[(item["class_name"],item["prefab_name"],
                        tuple(round(255*v) for v in colors[str(item["id"])])) for item in r["frame_nodes"]]
                        for r in json.loads((directory/"gt_annotations.json").read_bytes())}
                    rawinfo[now]=lookup
                signed=None; hit=False
                for f in arm["frames"]:
                    key=(now,f)
                    if key not in cache:
                        with Image.open(root/now/"0"/f"Action_{f:04d}_0_seg_inst.png") as im:
                            im=im.convert("RGB"); bins={v:k for k,v in im.getcolors(im.width*im.height)}
                        cache[key]=[(c,n) for c,n,col in rawinfo[now].get(f,[]) if bins.get(col,0)>=20]
                    possible={n for c,n in cache[key] if c==klass}
                    stats[mode]["paid"]+=1;hit|=target in possible
                    if len(possible)==1:signed=possible.pop();break
                stats[mode]["observed_target"]+=hit; stats[mode]["verified"]+=signed==target
                stats[mode]["wrong"]+=signed is not None and signed!=target
                stats[mode]["open"]+=signed is None
        for mode in MODES:
            off=expected["policies"][regime]["groups"]["all"][mode]
            assert all(off[k]==v for k,v in stats[mode].items())
    return dict(independent_rankings=n,distinct_current_decoded_masks=len(cache),
                reference_tasks=len(jobs),history_bags=len(bags),results_sha256=hashlib.sha256(report.read_bytes()).hexdigest())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for field in ("work","seal","results","out"):ap.add_argument(field,type=Path)
    a=ap.parse_args();a.out.write_text(json.dumps(check(a.work,a.seal,a.results),sort_keys=True,indent=2)+"\n")
