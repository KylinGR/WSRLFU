"""Receipt-dependent nonrepeating choices matched across the two physical placements."""
from itertools import product
import numpy as np

GEOMS=("together","split")
CONTRACTS=("raw","verdict")
CELLS=tuple(product(GEOMS,CONTRACTS))
TAGS={"together":("|","|A","|B","|AB","|BA","A|","A|B","B|","B|A","AB|","BA|"),
      "split":("|","|A","|B","|AB","|BA","A|","A|B")}
METRICS=("mission_loss","elapsed_seconds","full_service","physical_service","wrong_requested","unknown_requested",
         "early_scans","late_scans","completed_lift_legs")


def state(records):
    values=[None]*4
    for r in records:
        if r["turned"]:
            for i,y in enumerate(r["bits"]):
                if y in (0,1):values[2*r["side"]+i]=y
    return tuple(values)


def answer(bits,contract):
    if contract=="raw":return None if None in bits else bits
    if 1 in bits:return True
    return False if all(v==0 for v in bits) else None


def candidates(geometry,start):
    if not start:return ("pass_A","pass_B")
    if geometry=="split":return ("start_A_0",)
    return tuple(f"start_{site}_{mask}" for site in ("A","B") for mask in range(32))


def pick(rows,name,contract,req):
    parts=name.split("_");site=parts[1];other="B" if site=="A" else "A"
    if parts[0]=="pass":
        if not req:return "|"
        bits=state(rows["|"+site]["late_reads"])
        return "|"+site if answer(bits,contract) is not None else "|"+site+other
    bits=state(rows[site+"|"]["early_reads"])
    if answer(bits,contract) is not None:return site+"|"
    local=bits[:2] if site=="A" else bits[2:]
    code=4 if None in local else local[0]+2*local[1]
    if (int(parts[2])>>code)&1:return site+other+"|"
    return site+"|"+(other if req else "")


def outcome(row,word,contract,req):
    reads=row["early_reads"]+row["late_reads"]
    reply=answer(state(reads),contract)
    truth=answer(tuple((word>>j)&1 for j in range(4)),contract)
    correct=(not req) or (reply is not None and reply==truth)
    full=row["service"] and correct
    return np.array([row["seconds"]+120*(not full),row["seconds"],full,row["service"],
        bool(req and reply is not None and not correct),bool(req and reply is None),len(row["early_reads"]),len(row["late_reads"]),
        sum(e["event"].endswith("transport_end") for e in row["events"])],float)


def policy_values(data,geom,contract):
    names=candidates(geom,False)+candidates(geom,True)
    vals=np.empty((len(data),len(names),2,len(METRICS)))
    for i,sample in enumerate(data):
        rows=sample["geometries"][geom];word=sample["config"]["world"]
        assert set(rows)==set(TAGS[geom])
        for q in (0,1):
            physical={tag:outcome(row,word,contract,q) for tag,row in rows.items()}
            for j,name in enumerate(names):
                vals[i,j,q]=physical[pick(rows,name,contract,q)]
    return names,vals
