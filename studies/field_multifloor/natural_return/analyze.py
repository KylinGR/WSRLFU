"""Single-traversal geometric evidence across ordered real stair departures and returns."""
from collections import Counter
from pathlib import Path
import json,sys
import numpy as np
from registry import P,V,h5py
A=V.parent/'field_acquisition'
# Avoid importing this study's registry in the legacy acquisition helper.
import importlib.util
spec=importlib.util.spec_from_file_location('field_acquisition_observe',A/'observe.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from ouster.sdk import client

def main(by_start=False):
    n='spot_indoor_stairs';s=P/'source';reg=json.loads((P/'registry.json').read_text())[n]
    raw=json.loads((P/('raw_manifest.json' if by_start else 'end_raw_manifest.json')).read_text());stamps={v['pose']:v for v in raw['rows']}
    with h5py.File(s/(n+'_pose_gt.h5')) as f:S=f['Ln_T_L0'][:];W=np.linalg.inv(S)
    anchor=reg['early'];slots=[(r,z,j) for r in (2,4,6) for z in (-.55,0,.55) for j in range(4)]
    truth=[];records={};geometry=None;meta=(s/'metadata.json').read_text()
    stage={'ref1':reg['refs'][0],'ref2':reg['refs'][1],'early':anchor}
    for i,v in enumerate(reg['events'],1):
        stage['upper'+str(i)]=v['high']
        if v['low'] is not None:stage['return'+str(i)]=v['low']
    for key,idx in stage.items():
        with np.load(s/(('native_' if by_start else 'end_native_')+f'{idx:04d}.npz')) as f:ranges=f['ranges']
        if geometry is None:geometry=mod.get_geometry(meta,ranges.shape)
        points=geometry[0](ranges).reshape(-1,3);good=ranges.ravel()>0;dist=np.linalg.norm(points-geometry[2],axis=1)
        vals=[]
        for r,z,j in slots:
            x=(1,0,-1,0)[j];y=(0,1,0,-1)[j]
            place=W[anchor]@np.asarray([r*x,r*y,z,1.]);center=(S[idx]@place)[:3]
            value,hits,through=mod.measure(center,points,good,dist,geometry)[.35,float('inf')]
            vals.append(dict(value=value,hits=hits,through=through))
        records[key]=vals
    ref=np.asarray([a['value'] if a['value']==b['value'] else -1 for a,b in zip(records['ref1'],records['ref2'])]);mask=ref>=0
    def values(tag):return np.asarray([i['value'] for i in records[tag]])
    def counts(tag):
        v=values(tag);return dict(agree=int(((v==ref)&mask).sum()),unknown=int(((v<0)&mask).sum()),disagree=int(((v>=0)&(v!=ref)&mask).sum()))
    def combined(x,y):
        if x==1 or y==1:return 1
        return 0 if x==y==0 else -1
    def pair(tag):
        v=values(tag);z=Counter()
        for i in range(0,len(ref),2):
            if not mask[i:i+2].all():continue
            x,y=v[i:i+2];w,k=ref[i:i+2];bits=(x,y)==(w,k)
            z['n']+=1;z['raw_reads']+=2;z['bool_reads']+=1+int(x!=1)
            z['raw_agree']+=bits;z['raw_unknown']+=min(x,y)<0
            z['bool_agree']+=combined(x,y)==combined(w,k);z['bool_unknown']+=combined(x,y)<0
        return {k:int(v) for k,v in z.items()}
    result=dict(sequence=n,labels=int(mask.sum()),surface=int((ref==1).sum()),open=int((ref==0).sum()),
                outcomes={tag:counts(tag) for tag in stage if not tag.startswith('ref')},pairs={tag:pair(tag) for tag in stage if not tag.startswith('ref')},cycles=[])
    for i,e in enumerate(reg['events'],1):
        if e['low'] is None:continue
        high=values('upper'+str(i));low=values('return'+str(i));lost=mask&(values('early')==ref)&(high<0)
        result['cycles'].append(dict(index=i,early_agreed_upper_unknown=int(lost.sum()),restored=int((lost&(low==ref)).sum()),
            still_unknown=int((lost&(low<0)).sum()),different=int((lost&(low>=0)&(low!=ref)).sum())))
    result['max_raw_end_pose_difference_ms']=max(abs(z['pose_us']-z['lidar_e']) for z in raw['rows'])/1.e3
    result['max_rgb_pose_difference_ms']=max(abs(z['pose_us']-z['rgb_us']) for z in raw['rows'])/1.e3
    (P/('start_sensitivity.json' if by_start else 'results.json')).write_text(json.dumps(result,indent=2)+'\n')
    (P/('start_receipts.json' if by_start else 'receipts.json')).write_text(json.dumps(dict(registry_slots=slots,frame_index=stage,probes=records),indent=2)+'\n')
    print(result)
if __name__=='__main__':main('--start-sensitivity' in sys.argv)
