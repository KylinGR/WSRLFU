"""Adjudicate sealed transfer actions with both name criteria and measure concentrated effects."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avd_recurrent_transfer"))
from collect import catalog
from score import correct


def load(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def aliases(conf, obj):
    return next((set(conf[g]) for g in ("nature_valley","soap","honey_bunches") if obj in conf[g]), {obj})


def analyze(a):
    raw = load(a.traces)
    _, conf = catalog(a.repo)
    refs = {(r["suite"], r["idx"]):r for r in load(a.original)}
    scenes = {r["ticket"][4] for r in raw["never"]}
    labels = {s:json.loads((a.data/s/"annotations_new.json").read_bytes()) for s in scenes}
    def adjudicate(r):
        suite, idx, obj, start, scene = r["ticket"]
        frame, _, last, _ = r["events"][-1]
        if last:
            assert len(r["events"])==125
            return ("open", "open")
        return tuple("correct" if correct(labels[scene][frame], obj, allowed) else "wrong" for allowed in (aliases(conf, obj), {obj}))

    metrics, examples = {}, {}
    for mode, rows in raw.items():
        tables = defaultdict(Counter)
        transitions = defaultdict(Counter)
        cluster = defaultdict(lambda:defaultdict(set))
        elapsed = defaultdict(list)
        seen, sample = {}, {}
        for r, pre, alt in zip(rows, raw["never"], raw["once"]):
            assert r["ticket"] == pre["ticket"] == alt["ticket"]
            suite, idx, obj, start, room = r["ticket"]
            old, new = adjudicate(pre), adjudicate(r)
            ref = refs[suite, idx]
            assert (old[0]=="correct", old[1]=="correct", len(pre["events"])) == (ref["native"], ref["exact"], ref["n"])
            first = r["first"]
            chosen = bool(first and first["chosen_deferral"])
            if first:
                want = bool(first["eligible"] and (mode=="once" or (mode=="detector" and first["raw_confidence"]<.1)))
                assert chosen == want
            assert r["events"] == (alt["events"] if chosen else pre["events"])
            steps, inc = len(r["events"]), len(r["events"])-len(pre["events"])
            key = room, obj, start
            scopes = ["jobs",suite,room,"target/"+str(obj),room+"/target/"+str(obj)]
            if key not in seen:
                scopes.append("unique_starts")
                seen[key] = r["events"]
            else:
                assert seen[key]==r["events"]
            for scope in scopes:
                t = tables[scope]
                t.update(assigned=1, deferrals=int(chosen), eligible=int(bool(first and first["eligible"])),
                         first_sign=int(bool(first)), steps=steps, extra_steps=inc,
                         alias_only_correct=int(new[0]=="correct" and new[1]!="correct"))
                if chosen:
                    elapsed[scope].append(inc)
                for k, criterion in enumerate(("native","exact")):
                    before, after = old[k], new[k]
                    t[criterion+"_"+after]+=1
                    transitions[scope][criterion+"/"+before+"_to_"+after]+=1
                    if (after=="correct") != (before=="correct"):
                        tag=criterion+("/gain" if after=="correct" else "/loss")
                        for f, v in (("start",(room,obj,start)),("home",(room,)),("home_target",(room,obj)),
                                     ("first_view",(room,obj,first["frame"])),("last_view",(room,obj,r["events"][-1][0]))):
                            cluster[scope][tag+"/"+f].add(v)
                    if before!=after:
                        tag=criterion+"/"+before+"_to_"+after
                        if tag not in sample:
                            sample[tag]=dict(suite=suite,index=idx,room=room,obj=obj,original_steps=steps-inc,new_steps=steps,
                                             detector_confidence=first["raw_confidence"])
        metrics[mode]={}
        for name,table in tables.items():
            es=sorted(elapsed[name]);n=len(es);median=(es[(n-1)//2]+es[n//2])/2 if n else None
            metrics[mode][name]=dict(counts=table,transitions=transitions[name],
                             distinctive_gains_and_losses={k:len(v) for k,v in cluster[name].items()},
                             median_extra_steps_on_deferred_jobs=median)
        examples[mode]=sample
        print(mode,metrics[mode]["jobs"]["counts"],flush=True)
    file_hash=lambda p:sha256(p.read_bytes()).hexdigest()
    out=dict(metrics=metrics,first_changed_cases=examples,trace_sha256=file_hash(a.traces),original_jobs_sha256=file_hash(a.original))
    a.out.write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("repo","data","traces","original","out"):
        p.add_argument(k,type=Path)
    analyze(p.parse_args())
