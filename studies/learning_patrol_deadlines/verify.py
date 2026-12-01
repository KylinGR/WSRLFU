"""Verify real paid feedback, deterministic constraints and independent dynamic values."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np
from actors import Actor
from online import ENVS,H0,OPERATING,STEPS,tasks,model_from,Grant
from records import Bank,bill,cells_for,load,dump
from receipt_age import HAZARDS,values

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"go2_scheduled_evidence"))
from score import DIMS,stats as original_stats


def raw_checks(native):
    reading=0
    for split in ("fit","test","offgrid"):
        bank=Bank(native,split)
        for path in (native/split).glob("*/*.json"):
            row=load(path);y=original_stats(row)
            li=bank.leads.index(row["lead"])
            lag=row["lag"]
            di=bank.lags.index(lag) if lag else 0
            a=1 if lag else 0
            x=bank.metrics[li,di,a,row["layout"],row["wing"]].mean(axis=0)
            assert np.allclose([y[k] for k in DIMS],
                               [bill(x),x[0],x[1],x[2],x[4],x[3],x[5],x[6]])
            reading+=1
        for j in range(1,len(bank.lags)):
            np.testing.assert_allclose(bank.metrics[:,0,0],bank.metrics[:,j,0])
        z=bank.metrics[...,-1]
        assert np.all(z[:,:,0]<0) and np.all((z[:,:,1]>=0)==bank.metrics[:,:,1,...,5])
    assert reading==936
    return reading


class RestrictedTable:
    def __init__(self,bank,indices):
        self.metrics=self
        self.bank=bank;self.indices=indices;self.t=0
    def __getitem__(self,key):
        if self.t>=len(self.indices) or tuple(key)!=self.indices[self.t]:
            raise PermissionError("unissued native record")
        self.t+=1
        return self.bank.metrics[key]


def gated(native,tr,arc):
    nr=0
    for env in ENVS:
        bank=Bank(native,"test" if env=="old" else "offgrid")
        fit=model_from(np.array(tr["metrics"])[cells_for(tr["leads"],env!="old")],H0)
        for n in OPERATING:
            choices=arc[env+"__"+n+"__actions"];data=arc[env+"__"+n+"__receipt"]
            for k in (0,1,2,3,31,63,95,127):
                rng=np.random.default_rng(np.random.SeedSequence([1865001201,k,ENVS.index(env)]))
                l,lo,w,c,s=tasks(k,bank.layouts,env)
                indices=[(l[i],-1 if s[i] else 0,int(choices[k,i]),lo[i],w[i],c[i]) for i in range(STEPS)]
                table=RestrictedTable(bank,indices);g=Grant(table,(l,lo,w,c,s));actor=Actor(n,fit,rng)
                for i in range(STEPS):
                    try:
                        opposite=indices[i][:2]+(1-indices[i][2],)+indices[i][3:]
                        table[opposite]
                        raise AssertionError("unissued file accessible")
                    except PermissionError:
                        pass
                    a=actor.choose(l[i],STEPS-i)
                    assert a==choices[k,i]
                    receipt=g.issue(i,a)
                    np.testing.assert_allclose(receipt,data[k,i],atol=1.e-10)
                    actor.observe(l[i],a,receipt);nr+=1
                assert g.next==table.t==STEPS
    return nr


def tariffs(native,tr,out):
    published=load(out/"tariff_results.json")["prices"]
    by={}
    for split in ("fit","test","offgrid"):
        keys={}
        for p in sorted((native/split).glob("*/*.json")):
            z=load(p);raw=original_stats(z)
            keys.setdefault((z["lead"],z["lag"]),[]).append([raw[x] for x in ("elapsed","reads","open","unsupported")])
        by[split]={k:np.mean(v,axis=0) for k,v in keys.items()}
    count=0
    for key,model in tr["policies"].items():
        fee,om,err=map(int,key.split("/"));weights=np.array([1,fee,om,err])
        for split,b in by.items():
            gain={k:float(weights@(v-b[k[0],0])) for k,v in b.items() if k[1]}
            if split=="fit":
                axis=sorted(set(l-d for l,d in gain))
                cs=[axis[0]-1,axis[-1]+1]+[(a+b)/2 for a,b in zip(axis,axis[1:])]
                prices={t:sum(weights@b[l,0 if l-d<=t else d] for l,d in gain)/len(gain) for t in cs}
                cutoff=min(cs,key=lambda t:(round(prices[t],10),t))
                assert cutoff==model["cut"]
            else:
                actual=published[split][key]
                assert actual["cutoff_optimal_or_tied"]==sum(abs(v)<1e-7 or (v>0)==(l-d<=model["cut"]) for (l,d),v in gain.items())
                assert abs(actual["early_only_price"]-sum(max(-v,0.) for v in gain.values())/len(gain))<1.e-7
                assert abs(actual["late_only_price"]-sum(max(v,0.) for v in gain.values())/len(gain))<1.e-7
            count+=1
    return count


def main(native,out,trace):
    tr=load(out/"training.json")
    assert tr["protocol_sha256"]==sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest()
    rows=raw_checks(native)
    with np.load(trace,allow_pickle=False) as ar:
        guarded=gated(native,tr,ar)
    count=tariffs(native,tr,out)
    ex=load(out/"exact_results.json")
    age=load(out/"receipt_age_results.json")
    dual=[]
    for env in ("old","new_fast_switch"):
        split="test" if env=="old" else "offgrid"; h=H0 if env=="old" else 1/8
        dual.append(abs(ex["environments"][env]["exact_permission_values"]["remember_only_paid"]-age[split]["prices"][str(h)]["value_by_horizon"]["128"]))
    det=load(out/"deterministic_fit.json")["clocks"]
    policy=load(out/"deterministic_frozen.json");actions=0;integers=0
    for c,per in policy.items():
        for name,z in per.items():
            vals=det[c][name]["box"];lo,hi=vals["independent_binary_bounds"]
            assert max(abs(lo-vals["value"]),abs(hi-vals["value"]))<2.e-6;integers+=1
            for p in z.values():
                for history,value in p.items():
                    assert value==1.
                    entries=history.split("/");a=entries[-1];side=any(k.startswith("side=") for k in entries[:-1])
                    if a.startswith("read"):
                        assert name!="no_lower" or a!="read0"
                        assert name!="no_upper" or a!="read1"
                        assert name!="both_early_only" or not side
                        assert name!="both_late_only" or side
                    actions+=1
    assert max(dual)<1.e-8
    good=dict(native_branch_outcomes_verified=rows,individual_cargo_outcomes=2*rows,strictly_denied_unchosen_counterfactuals=guarded,
              decisions_reproduced_under_denial=guarded,independently_rebuilt_tariff_bank_pairs=count,
              independent_binary_solver_checks=integers,deterministic_realizations_checked=actions,
              largest_backward_value_vs_forward_distribution=ex["max_bellman_vs_independent_error"],
              two_exact_model_memory_values_max_discrepancy=max(dual),across_job_native_bank_resampling=True)
    dump(out/"verification.json",good);print(good)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("native","out","trace"):ap.add_argument(k,type=Path)
    a=ap.parse_args();main(a.native,a.out,a.trace)
