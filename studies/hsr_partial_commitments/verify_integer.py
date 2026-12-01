"""Realize the count-model alternatives as RGB bytes on the original old 3D points."""
import argparse
from collections import Counter
from hashlib import sha256
import gzip,json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
from matplotlib.colors import hsv_to_rgb,rgb_to_hsv

from native_field_score import NativeScorer,header,decision,geometry,one_table,table_member,decode_pcd,pcd_member


def palette():
    """One quantized RGB color in each of the actual 72 chromatic and 5 gray bins."""
    hsv=[((h+.5)/12,s,(v+.5)/3) for h in range(12) for s in (.35,.75) for v in range(3)]
    hsv += [(0,0,(i+.5)/5) for i in range(5)]
    return np.rint(255*hsv_to_rgb(np.array(hsv))).astype('u1')


def run(args):
    F=json.loads(args.private.read_bytes());cases=F['alternatives']
    original=json.loads(gzip.decompress(args.original.read_bytes()))['runs']
    verified=Counter();ids=set();distinct_names=set();separated=set();pal=palette()
    with ZipFile(args.archive) as archive,TemporaryDirectory() as tmp:
        judge=NativeScorer(archive,args.visual,tmp)
        for r in cases:
            room,old,dt,name,call=(r[k] for k in ('room','old','date','name','call'));key=(room,old,dt,name,call)
            ep=original[f'0.8|scope|{room}|{old}']
            day=next(d for d in ep['dates'] if d['visit']==dt);src=tuple(day['rows'][name]['source'])
            sd,sp,sk=src;paid=set();i=0
            for t in day['rounds']:
                paid.update(t['grants'])
                ref=judge.query(room,old,dt,name,src,tuple(sorted(paid)),'0.8')
                if ref is not None:i+=1
                if i==call:break
            positions,z,n,ctx,initial=ref
            assert n==r['source_points'] and initial==r['classifier_original']
            if sk<0:
                _,masks=judge.mask.masks(room,sd)
                idx=np.array(sorted(max((v for nm,v,_ in masks[sp] if nm==name),key=len)),dtype=int)
            else:idx=judge.plane(room,sd,sp)[sk][0]
            xyz,rgb=decode_pcd(archive.read(pcd_member(room,sd,sp)))
            spec=geometry.planes(one_table(archive.read(table_member(room,sd)),sp))[0]
            oldpoints=xyz[idx];height=geometry.above(oldpoints,spec)
            oldxy,orig,oldshape=geometry.features(oldpoints,rgb_to_hsv(rgb[idx].astype(float)/255),height)
            assert np.array_equal(orig,z)
            pix=np.repeat(pal,np.array(r['raw_hist_alternate'],dtype=int),axis=0)
            xy,alt,shape=geometry.features(oldpoints,rgb_to_hsv(pix.astype(float)/255),height)
            assert len(pix)==n and np.array_equal(oldxy,xy) and np.array_equal(oldshape,shape)
            assert sha256(alt.astype('<f8').tobytes()).hexdigest()==r['alt_sha256']
            assert header(z,1)==header(alt,1) and sha256(header(alt,1)).hexdigest()==r['header_sha256']
            j=decision(ctx,alt);assert j==r['classifier_alternate']!=initial
            pi,pj=positions[initial],positions[j]
            assert pi[0]==pj[0]==r['certified_support']
            a=judge.mask.matches(room,dt,*pi);b=judge.mask.matches(room,dt,*pj)
            assert sorted(a)==r['physical']['base']['matched_names'] and sorted(b)==r['physical']['alternate']['matched_names']
            if a and b and not a&b:distinct_names.add(key)
            if r['physical']['center_separation_m']>.2:separated.add(key)
            ids.add(key);verified['verified_historical_rgb_recolorings']+=1
    verified.update(distinct_queries_with_rgb_witness=len(ids),disjoint_author_name_queries=len(distinct_names),
                    over_20cm_queries=len(separated))
    return verified

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','visual','original','private','summary'):p.add_argument(k,type=Path)
    a=p.parse_args();a.summary.write_text(json.dumps(run(a),sort_keys=True,indent=2)+'\n')
