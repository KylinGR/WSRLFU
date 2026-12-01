"""Construct two potential Go2 sensor outcomes for offline evaluation of an issued action."""
from pathlib import Path
import json
import numpy as np

METRICS=("elapsed","reads","correct","open","unsupported","active","complete","clock")
EARLY, LATE = 0, 1
FEE=(8,90,180)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")


def load(path):
    return json.loads(Path(path).read_bytes())


def bill(metrics,prices=FEE):
    fee,omit,wrong=prices
    return metrics[...,0]+fee*metrics[...,1]+omit*metrics[...,3]+wrong*metrics[...,4]


def decode(row,cargo):
    active=int(row["side"]==1)
    calls=[event for event in row["events"] if event["a"].startswith("read")]
    assert len(calls)==int(row["lag"]==0 or active)
    duration=-1.
    if row["lag"] and calls:
        time=calls[0]["elapsed"]
        duration=time[1]-time[0]
        assert abs(duration-row["lag"])<1.e-6
    correct=wrong=0
    if active and row["receipt"]:
        sig,=[r for r in row["receipt"] if r["open"]==1 and r["cargo"]==cargo]
        if sig["y"]>=0:
            correct=int(sig["y"]==cargo and row["served"] and sig["eligible"])
            wrong=1-correct
    return [row["elapsed"],len(calls),correct,active-correct-wrong,wrong,active,int(row["served"]),duration]


class Bank:
    def __init__(self,native,split):
        self.leads=(28,33,36,41) if split=="offgrid" else (24,31,38,45)
        self.lags=(2,6,10,14) if split=="offgrid" else (4,8,12)
        self.layouts={"fit":6,"test":12,"offgrid":9}[split]
        self.metrics=np.empty((len(self.leads),len(self.lags),2,self.layouts,2,2,len(METRICS)))
        for i in range(self.layouts):
            for wing in range(2):
                folder=Path(native)/split/f"{i:02d}_{wing}"
                for li,lead in enumerate(self.leads):
                    early=load(folder/f"lead{lead}_lag0.json")
                    for di,delay in enumerate(self.lags):
                        late=load(folder/f"lead{lead}_lag{delay}.json")
                        assert early["nav"]==late["nav"] and early["side"]==late["side"]
                        self.metrics[li,di,:,i,wing]=[[decode(r,c) for c in (0,1)] for r in (early,late)]
        assert len(list((Path(native)/split).glob("*/*.json")))==len(self.leads)*(len(self.lags)+1)*self.layouts*2

    def averages(self):
        return self.metrics.mean(axis=(3,4,5))


def cells_for(bank, offgrid):
    if not offgrid:
        return list(range(4))
    return [min(range(len(bank)),key=lambda i:(abs(lead-bank[i]),bank[i])) for lead in (28,33,36,41)]
