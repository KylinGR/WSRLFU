"""Paired physical cost decomposition for a finite failure bill and certified answers."""
from pathlib import Path
import json
import numpy as np
from contracts import ORDERS, physical_answer, reply, needs_origin

HERE=Path(__file__).resolve().parent

def price(row,f):
    return row['seconds']+f*(not row['service'])

def terms(doc,direction,order,q,f):
    rows=doc['rows']
    e,p,r=[rows[direction+'_'+t] for t in ('early','pass','return')]
    issued_possible=next(ev for ev in p['events'] if ev['event']=='dispatch')['ok']
    revisit=bool(issued_possible and needs_origin(p['receipts'],order))
    z=r if revisit else p
    truth=physical_answer(doc['config']['world'],order)
    def report_bill(row):
        return f*(row['service'] and reply(row['receipts'],order)!=truth)
    common=price(e,f)-price(p,f)
    effect=-q*int(revisit)*(price(r,f)-price(p,f))
    answer=q*(report_bill(e)-report_bill(z))
    return np.array([common,effect,answer],dtype=float)

def audit(folder,out):
    original=json.loads((HERE/'results.json').read_bytes())
    docs=[json.loads(p.read_bytes()) for p in sorted(folder.glob('layout_*.json'))]
    rows={}
    for dr in ('up','down'):
        for label,order in ORDERS.items():
            vals=np.array([terms(doc,dr,order,.25,120.) for doc in docs])
            x=vals.mean(axis=0)
            key=dr+'_'+label
            rows[key]=dict(common_early_minus_direct=float(x[0]),avoided_contingent_revisit=float(x[1]),additional_answer_bill=float(x[2]),early_minus_pass=float(x.sum()))
            if folder==HERE/'test_raw':
                assert abs(original['cells'][key]['delta'][0]-x.sum())<1e-9
    out.write_text(json.dumps(rows,indent=2)+'\n')
    return rows

if __name__=='__main__':
    print(audit(HERE/'test_raw',HERE/'transport_loss.json'))
