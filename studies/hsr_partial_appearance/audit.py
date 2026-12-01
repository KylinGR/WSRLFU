"""Independently rerank actual candidate clouds after changing all unrequested appearance bins."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"hsr_closed_loop_reader"))
from broker import NativeBroker
from replay import instance,population,Visual
from rank import matrix,choose,minimum
from partial import BLOCKS,GroupStore,MemoryReader
from run import public_decision


class CheckingReader(MemoryReader):
    def __init__(self,classic,store):
        super().__init__(classic.gallery,store,"adaptive",(matrix,choose,minimum))
        self.exact=classic; self.rng=np.random.default_rng(1201181);self.audit=Counter()

    def pick(self,cache,room,date,card,cut):
        before=len(self.queries)
        decision=super().pick(cache,room,date,card,cut)
        if len(self.queries)==before:return decision
        observed=self.past[card["source"]]; all_blocks=self.store._blocks[card["source"]]
        missing=set(range(4))-set(observed)
        for rep in range(9 if missing else 1):
            synthetic=[]
            for g,v in enumerate(all_blocks):
                if g in observed or rep==0:synthetic.append(v)
                elif rep==1:synthetic.append(v[::-1])
                else:synthetic.append(self.rng.permutation(v))
            # Every modified group has exactly the same L1 and centered L2 moment.
            alt=dict(card,h=np.concatenate(synthetic))
            picked=self.exact.pick(cache,room,date,alt,cut)
            identify=lambda p: None if p is None else (p[0]["plane"],p[0]["local"])
            assert identify(picked)==identify(decision)
            self.audit["full_or_permuted_recomputations"]+=1
            self.audit["unread_bins_permuted"]+=bool(missing and rep)
        return decision


class LimitedStore:
    """The store never persists an unpublished fine block for this recorded run."""
    def __init__(self,tmp,allowed):
        self.root=tmp;self.allowed=allowed;self.opened=set()
    def filename(self,key,g):
        return self.root/(hashlib.sha256(key.encode()).hexdigest()+f"-{g}.npy")
    def register(self,key,vector):
        v=np.asarray(vector,dtype=float)
        moments=[]
        for g,s in enumerate(BLOCKS):
            x=v[s];moments.append((float(x.sum()),float(np.sqrt(np.sum((x-np.mean(x))**2)))))
            if (key,g) in self.allowed:np.save(self.filename(key,g),x)
        return moments
    def grant(self,key,g):
        if (key,g) not in self.allowed:raise PermissionError((key,g))
        self.opened.add((key,g));return np.load(self.filename(key,g),allow_pickle=False)


def main(a):
    req=json.loads(gzip.decompress(a.trace.read_bytes()))
    orig=json.loads(gzip.decompress(a.prior.read_bytes()))["runs"]
    logs={(v["room"],v["old"]):v for v in req if v["tag"]=="0.8/scope/adaptive"}
    total=Counter();broker=NativeBroker(a.work,a.geometry)
    for room,old,cards,route,classic,cuts in population(a.visual,a.work):
        raw=logs[room,old]
        allowed={(q["source"],g) for q in raw["requests"] for g in q["new_groups"]}
        with tempfile.TemporaryDirectory() as name:
            limited=LimitedStore(Path(name),allowed)
            for reader in (CheckingReader(classic,GroupStore()),MemoryReader(classic.gallery,limited,"adaptive",(matrix,choose,minimum))):
                hdr=[reader.header(f"old/{room}/{old}/{c['name']}",c) for c in cards]
                ep=instance(room,old,hdr,route,broker.day,reader,cuts["0.8"],"scope")
                assert public_decision(ep)==public_decision(orig[f"0.8|scope|{room}|{old}"])
                assert reader.queries==raw["requests"]
                if isinstance(reader,CheckingReader):total.update(reader.audit)
                else:
                    assert limited.opened==allowed and len(list(Path(name).glob("*.npy")))==len(allowed)
                    total["authorized_group_files"]+=len(allowed)
                    for key in reader.used_headers:
                        for g in set(range(4))-{i for k,i in allowed if k==key}:
                            assert not limited.filename(key,g).exists()
                            try:limited.grant(key,g)
                            except PermissionError:total["unread_files_absent_and_blocked"]+=1
                            else:raise AssertionError("unexpected group access")
        total["windows"]+=1
    total["policy_replays"]=total["windows"]*2
    a.out.write_text(json.dumps(dict(checks=total,source_trace_sha256=hashlib.sha256(a.trace.read_bytes()).hexdigest()),sort_keys=True,indent=2)+"\n")
    print(total)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("work","visual","geometry","trace","prior","out"):p.add_argument(n,type=Path)
    main(p.parse_args())
