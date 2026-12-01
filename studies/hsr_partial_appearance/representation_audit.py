"""Adjudicate the exact full-detail policy at each partial actor's actual observation history."""
import argparse
from collections import Counter,defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import numpy as np

from run import NativeBroker,population,instance,public_decision
from partial import BLOCKS
from permanent import CompressedTemplates,BudgetReader
from quantized import Reader


class FileLimitedTemplates(CompressedTemplates):
    def __init__(self,budget,root):
        super().__init__(budget);self.root=root;self.saved=set();self.omitted=set()
    def register(self,key,vector):
        moments=super().register(key,vector)
        for g in range(4):
            file=self.root/(sha256(key.encode()).hexdigest()+f"-{g}.npy")
            if g in self.rows[key]:
                np.save(file,self.rows[key][g]);self.saved.add(file)
                self.rows[key][g]=np.load(file,allow_pickle=False)
            else:
                assert not file.exists();self.omitted.add(file)
        return moments


class CheckExact:
    def set_oracle(self,original,allow=None):
        self.original=original;self.witness={};self.count=Counter();self.allowed=allow

    def header(self,key,card):
        # Only the independent evaluator receives the original vector alongside the new actor.
        self.witness[key]=dict(card,h=np.asarray(card["h"]).copy())
        result=super().header(key,card)
        if self.allowed is not None and key not in self.allowed:
            self.full_archive.pop(key,None)
        assert "h" not in result
        return result

    def pick(self,cache,room,date,card,cut):
        outcome=super().pick(cache,room,date,card,cut)
        full=self.original.pick(cache,room,date,self.witness[card["source"]],cut)
        loc=lambda a:None if a is None else (a[0]["plane"],a[0]["local"])
        got,expect=loc(outcome),loc(full)
        self.count["queries"]+=1;self.count["signed"]+=got is not None
        self.count["signed_inconsistent_with_full"]+=got is not None and got!=expect
        self.count["open_instead_of_full_name"]+=got is None and expect is not None
        return outcome


class CheckedBudget(CheckExact,BudgetReader):pass
class CheckedBits(CheckExact,Reader):pass


def check(a):
    refs=json.loads(gzip.decompress(a.prior.read_bytes()))["runs"]
    quant=json.loads(gzip.decompress(a.bits.read_bytes()))
    perm=json.loads(gzip.decompress(a.perm.read_bytes()))
    provider=NativeBroker(a.work,a.geometry);stats=defaultdict(Counter)
    for room,old,cards,route,classic,cuts in population(a.visual,a.work):
        q="0.8"
        arms=[("groups",b,m) for b in (0,5,24,29,48,53,77) for m in ("conservative","midpoint")]
        arms += [("bits",b,m) for b in (1,2,4,8) for m in ("reopen","permanent","approx")]
        for typ,b,mode in arms:
            tag=f"{q}/{b}/{mode}/{room}/{old}"
            original_trace=quant[tag] if typ=="bits" else perm[tag]
            with tempfile.TemporaryDirectory() as td:
                if typ=="groups":
                    store=FileLimitedTemplates(b,Path(td));reader=CheckedBudget(classic,store,mode);reader.set_oracle(classic)
                else:
                    allowed={k for k,_,exact in original_trace["decisions"] if exact} if mode=="reopen" else None
                    reader=CheckedBits(classic.gallery,b,mode);reader.set_oracle(classic,allowed)
                inputs=[reader.header(f"old/{room}/{old}/{c['name']}",c) for c in cards]
                ep=instance(room,old,inputs,route,provider.day,reader,cuts[q],"scope")
                assert public_decision(ep)==public_decision(original_trace["run"])
                if mode in ("conservative","reopen","permanent"):assert reader.count["signed_inconsistent_with_full"]==0
                if typ=="groups":
                    assert store.saved==set(Path(td).glob("*.npy"))
                    reader.count["physically_absent_group_files"]+=len(store.omitted)
                if mode=="reopen":
                    assert reader.allowed==set(reader.full_archive)==set(reader.fetched)
                    assert public_decision(ep)==public_decision(refs[f"{q}|scope|{room}|{old}"])
                    reader.count["archive_whole_vectors_absent"]+=len(set(reader.registered)-set(reader.full_archive))
                key=f"{typ}/{b}/{mode}";stats[key].update(reader.count)
        print(room,old,flush=True)
    a.out.write_text(json.dumps(dict(same_history=stats,real_replays=286,source_checks=dict(
        block=sha256(a.perm.read_bytes()).hexdigest(),quantized=sha256(a.bits.read_bytes()).hexdigest())),indent=2,sort_keys=True)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("work","visual","geometry","prior","perm","bits","out"):p.add_argument(n,type=Path)
    check(p.parse_args())
