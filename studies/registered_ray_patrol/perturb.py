from pathlib import Path
import argparse,json,zipfile
from collections import Counter
import numpy as np
from register import ROOT,load,queries,receipts,reference,write
from evaluate import TRAIN
def run(cache):
    rows=json.loads((ROOT/'measurements.json').read_text());reg=json.loads((cache/'sampling.json').read_text());z=zipfile.ZipFile(cache/'truth.zip');out=[]
    delta=np.diag([.05,.05,.02])
    for visit in sorted({r['visit'] for r in rows if r['visit'] not in TRAIN}):
        chosen=[r for r in rows if r['visit']==visit and r['menu'] and r['old'][0] and r['old'][0]==-r['current'][0]]
        if not chosen:continue
        old_name=visit.split('-')[0]+'-1';old,_=load(cache,old_name,reg[old_name],z);new,_=load(cache,visit,reg[visit],z);qs=queries(old)
        pos=[{'x':qs[r['query']]['x']+d} for r in chosen for d in np.vstack((delta,-delta))]
        mats=receipts(new,pos)
        for j,r in enumerate(chosen):
            lo=new[r['menu'][0]['station']]['t']-8;hi=new[r['menu'][1]['station']]['t']+8
            checks=[reference(new,mats,j*6+i,0,lo,hi) for i in range(6)]
            out.append(dict(visit=visit,query=r['query'],old=r['old'][0],current=r['current'][0],six=checks,all_six=all(v==r['current'][0] for v in checks),all_margins=all(v==r['old'][0] for v in r['old']) and all(v==r['current'][0] for v in r['current'])))
    write(ROOT/'perturbations.json',dict(checks=out,total=len(out),six=sum(r['all_six'] for r in out),margins=sum(r['all_margins'] for r in out),both=sum(r['all_margins'] and r['all_six'] for r in out),both_by_visit=dict(Counter(r['visit'] for r in out if r['all_margins'] and r['all_six']))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);run(p.parse_args().cache)
