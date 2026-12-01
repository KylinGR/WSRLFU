"""Room-clustered sensitivity of actual paired HSR interventions; no independence of writes assumed."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import gzip
import json
from pathlib import Path
import numpy as np


def sig(row):
    p=row["pick"]
    return (row["answer"],) if p is None else (row["answer"],p["plane"],p["local"])


def run(src):
    x=json.loads(gzip.decompress(src.read_bytes()))
    sums=defaultdict(Counter)
    for v in x["interventions"]:
        room,old,name,lag=v["room"],v["old"],v["name"],v["lag"]
        baseline=x["runs"][v["baseline"]]["dates"]
        alternative=v["episode"]["dates"]
        now=baseline[lag-1]["rows"][name]
        selected=now["pick"]["plane"]
        changed=selected!=now["prior_plane"]
        left=baseline[lag];right=alternative[lag]
        a,b=left["rows"][name],right["rows"][name]
        first=bool(a["asked"][:1]!=b["asked"][:1])
        c=Counter(total=1,first=first,pooled=set(left["opened"])!=set(right["opened"]),
                  report=sig(a)!=sig(b),support_change_prediction_disagrees=changed!=first)
        for group in ("all","room/"+room,"same_support/"+str(not changed),"source/"+now["how"],"lag/"+str(lag)):
            sums[group].update(c)
    rooms=[v for k,v in sums.items() if k.startswith("room/")]
    assert len(rooms)==5 and sums["all"]["total"]==70
    stats={}
    for key in ("first","report","pooled"):
        values=[]
        for selected in product(rooms,repeat=5):
            n=sum(x["total"] for x in selected)
            values.append(sum(x[key] for x in selected)/n)
        omit=[(sums["all"][key]-r[key])/(70-r["total"]) for r in rooms]
        stats[key]=dict(observed=sums["all"][key]/70,room_bootstrap_percentiles=np.quantile(values,[.025,.975]).tolist(),leave_one_room_out=[min(omit),max(omit)])
    return dict(events=sums,uncertainty=stats,cluster_replicates=5**5)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("trace",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    d=run(a.trace);a.out.write_text(json.dumps(d,sort_keys=True,indent=2)+"\n");print(json.dumps(d,indent=1))
