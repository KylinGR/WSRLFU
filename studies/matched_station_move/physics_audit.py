"""Independent paired-history, native range, elevator-contact and fixture checks."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from collect import config,SPLITS
from scene import HERE,MovedBuilding,TAGS,B_FIXTURES,A_X,B_X


def fixtures():
    models={name:MovedBuilding(name) for name in TAGS};geometries=[]
    for i in range(3):
        c=dict(config('dev',i),world=15)  # all four panels visible for the geometry check
        for m in models.values():m.setup(c)
        old,new=models['split'],models['together'];a,b=old.model,new.model
        np.testing.assert_array_equal(a.geom_size,b.geom_size);np.testing.assert_array_equal(a.geom_friction,b.geom_friction)
        np.testing.assert_array_equal(a.geom_quat,b.geom_quat)
        np.testing.assert_array_equal(a.body_pos,b.body_pos);np.testing.assert_array_equal(old.d.qpos,new.d.qpos)
        delta=np.asarray([A_X-B_X,0,-c['height']])
        moved=[]
        for k in range(a.ngeom):
            name=a.geom(k).name
            actual=b.geom_pos[k]-a.geom_pos[k]
            np.testing.assert_allclose(actual,delta if name in B_FIXTURES else np.zeros(3),atol=1e-12,rtol=0)
            if name in B_FIXTURES:moved.append(name)
        assert set(moved)==set(B_FIXTURES)
        geometries.append(dict(height=c['height'],moved=moved,translation=delta.tolist(),unchanged_geoms=a.ngeom-len(moved),initial_qpos_match=True))
    return geometries


def cutoff(row,key):
    return next(e for e in row['events'] if e['event']==key)


def check_one(d,arrays):
    counts=Counter();errors=[];max_offer_error=0.;cfg=d['config'];entries=d['geometries']
    def compare_prefix(g0,t0,g1,t1,event):
        nonlocal max_offer_error
        a,b=entries[g0][t0],entries[g1][t1];aa=arrays[g0+'_'+t0];bb=arrays[g1+'_'+t1]
        e0,e1=cutoff(a,event),cutoff(b,event)
        if not e0['ok'] and event=='service_before_request':
            assert e0==e1
        assert e0==e1,(cfg['i'],g0,t0,g1,t1,event)
        pa=aa[aa[:,0]<=e0['time']+1e-6];pb=bb[bb[:,0]<=e1['time']+1e-6]
        assert np.array_equal(pa,pb),(cfg['i'],g0,t0,g1,t1,event)
        counts['paired_exact_prefixes']+=1;counts['paired_exact_prefix_samples']+=len(pa)
        if event=='service_before_request':
            max_offer_error=max(max_offer_error,abs(e0['pose'][0]-B_X));counts['shared_offer_comparisons']+=1
    for g in TAGS:
        expected=set(TAGS[g]);assert set(entries[g])==expected
        for tag,row in entries[g].items():
            a=arrays[g+'_'+tag];assert a.shape[1]==22 and np.all(np.isfinite(a)) and (np.diff(a[:,0])>0).all()
            counts[g+'_paths']+=1;counts[g+'_service']+=row['service'];counts['telemetry_samples']+=len(a)
            levels=['lower','upper']
            before,after=tag.split('|')
            for ch in after:levels.append('upper' if (g=='split' and ch=='B') else 'lower')
            levels.append('upper')
            expected_rides=sum(a!=b for a,b in zip(levels,levels[1:]))
            rides=0
            for e in row['events']:
                if e['event'].endswith('transport_start'):
                    assert e['support_feet']>0 and e['support_N']>0 and max(map(abs,e['doors']))<.026
                    rides+=1
            counts[g+'_boardings']+=rides
            if row['service']:assert rides==expected_rides
            for early,measured,scheduled in [(True,row['early_reads'],before),(False,row['late_reads'],after)]:
                if row['service']:assert ''.join('AB'[r['side']] for r in measured)==scheduled
                for r in measured:
                    side=r['side'];deck='upper' if g=='split' and side else 'lower'
                    assert r['deck']==deck and (r['station']==([B_X,cfg['height']] if deck=='upper' else [A_X,0.]))
                    counts['purchased_views']+=1
                    counts[g+'_B_upper_views']+=int(side==1 and deck=='upper');counts[g+'_B_lower_views']+=int(side==1 and deck=='lower')
                    for j,receipt in enumerate(r['receipts']):
                        plane=receipt['plane']
                        value=-1
                        if receipt['gauge_coverage'] and plane is not None:
                            if abs(plane-1.48)<.025:value=1
                            elif abs(plane-1.90)<.025:value=0
                        assert value==receipt['bit']==r['bits'][j]
                        if value>=0:
                            expected_hit='panel_'+str(2*side+j) if value else 'back_'+str(side)
                            assert receipt['hit_geom']==expected_hit
                            counts['read_channels']+=1
                            counts['wrong_read_channels']+=int(value!=(cfg['world']>>(2*side+j))%2)
                        else:counts['unresolved_read_channels']+=1
        for group in sorted(set(tag.split('|')[0] for tag in expected)):
            ref=group+'|'
            for t in sorted(expected):
                if t!=ref and t.split('|')[0]==group:compare_prefix(g,ref,g,t,'service_before_request')
        for first,more in [('|A','|AB'),('|B','|BA')]:
            if entries[g][first]['late_reads'] and entries[g][more]['late_reads'] and all(r['turned'] for r in (entries[g][first]['late_reads'][0],entries[g][more]['late_reads'][0])):
                compare_prefix(g,first,g,more,'read_'+first[1])
                assert entries[g][first]['late_reads'][0]==entries[g][more]['late_reads'][0]
        if g=='together':
            for one,two in [('A|','AB|'),('B|','BA|')]:
                if entries[g][one]['early_reads'][0]['turned']:compare_prefix(g,one,g,two,'read_'+one[0])
    for t in ('|','A|','|A'):
        compare_prefix('split',t,'together',t,'service_before_request')
        assert entries['split'][t]['early_reads']==entries['together'][t]['early_reads']
        assert entries['split'][t]['late_reads']==entries['together'][t]['late_reads']
        # No B is inspected anywhere on these complete shifts.
        assert np.array_equal(arrays['split_'+t],arrays['together_'+t])
        counts['entire_control_trajectory_pairs']+=1
    return counts,max_offer_error


def main():
    p=argparse.ArgumentParser();p.add_argument('split',choices=SPLITS);p.add_argument('--fixtures',action='store_true');args=p.parse_args()
    files=sorted((HERE/(args.split+'_raw')).glob('layout_*.json'));assert len(files)==SPLITS[args.split][1]
    total=Counter();bmax=0.;hashes={}
    for i,f in enumerate(files):
        d=json.loads(f.read_bytes());assert d['config']==config(args.split,i)
        with np.load(f.with_suffix('.npz')) as z:counts,m=check_one(d,{k:z[k] for k in z.files})
        total.update(counts);bmax=max(bmax,m)
        hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest();hashes[f.with_suffix('.npz').name]=hashlib.sha256(f.with_suffix('.npz').read_bytes()).hexdigest()
    out=dict(split=args.split,layouts=len(files),maximum_dispatch_x_error_m=bmax,counts=total,source_file_hashes=hashes)
    if args.fixtures:out['paired_geometry']=fixtures()
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
