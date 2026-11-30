"""Independent Intel Embree intersections in original Replica coordinates, using the label on the hit face."""
from pathlib import Path
import argparse,json
import numpy as np
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
def run(source,rays):
    with source.open('rb') as f:
        n=m=None
        while True:
            l=f.readline()
            if l.startswith(b'element vertex'):n=int(l.split()[-1])
            if l.startswith(b'element face'):m=int(l.split()[-1])
            if l.strip()==b'end_header':break
        off=f.tell()
    vt=np.dtype([('xyz','<f4',3),('normal','<f4',3),('rgb','u1',3)])
    ft=np.dtype([('n','u1'),('indices','<u4',4),('id','<u2')])
    vertices=np.memmap(source,mode='r',dtype=vt,offset=off,shape=(n,))
    faces=np.memmap(source,mode='r',dtype=ft,offset=off+n*vt.itemsize,shape=(m,))
    assert np.all(faces['n']==4) and source.stat().st_size==off+n*vt.itemsize+m*ft.itemsize
    tri=np.empty((2*m,3),'i4');tri[::2]=faces['indices'][:,[0,1,2]];tri[1::2]=faces['indices'][:,[0,2,3]]
    scene=EmbreeScene();mesh=TriangleMesh(scene,np.ascontiguousarray(vertices['xyz']),tri)
    r=np.load(rays)
    def original(x):return np.ascontiguousarray(np.stack([x[:,0],-x[:,2],x[:,1]],axis=1),dtype='f4')
    summaries={}
    import itertools
    pvec=np.array([(x,y) for y in range(7,256,16) for x in range(7,256,16)]);zcos=1/np.sqrt(1+((pvec[:,0]+.5-128)/(128/np.tan(np.deg2rad(40))))**2+((pvec[:,1]+.5-128)/(128/np.tan(np.deg2rad(40))))**2);zcos=np.tile(zcos,len(r['origin'])//len(zcos))
    for name,tr in [('registered',original),('omitting_axis_change',lambda x:np.ascontiguousarray(x,dtype='f4'))]:
        out=scene.run(tr(r['origin']),tr(r['direction']),output=1)
        hit=out['primID']>=0;prim=out['primID'][hit]
        ids=faces['id'][prim//2];gold=np.asarray(r['mask'])[hit]
        uv=np.array([1-out['u'][hit]-out['v'][hit],out['u'][hit],out['v'][hit]]).T
        rgb=(vertices['rgb'][tri[prim]]*uv[:,:,None]).sum(1);cam=r['rgb'][hit]
        corr=float(np.corrcoef(rgb.ravel(),cam.ravel())[0,1])
        unique,counts=np.unique(ids[ids==gold],return_counts=True)
        test_pairs,count_pairs=np.unique(np.column_stack((ids,gold)),axis=0,return_counts=True)
        summaries[name]={'rays':len(hit),'offset_counts':{i:int(np.sum((ids.astype(int)+i)==gold)) for i in range(-3,4)},'largest_native_source_pairs':[(test_pairs[i].tolist(),int(count_pairs[i])) for i in np.argsort(-count_pairs)[:12]],'source_hits':int(hit.sum()),'instance_identity_matches':int((ids==gold).sum()),'distinct_matched_original_instances':len(unique),'top_instance_match_counts':sorted([(int(a),int(b)) for a,b in zip(unique,counts)],key=lambda x:-x[1])[:12],'rgb_vertex_interpolant_raw_channel_correlation':corr,'median_raw_vertex_color_difference':float(np.median(np.abs(rgb-cam)))}
    test=[]
    for perm in itertools.permutations((0,1,2)):
        for signs in itertools.product((-1,1),repeat=3):
            tr=lambda a:np.ascontiguousarray(a[:,perm]*np.array(signs),dtype='f4')
            rr=scene.run(tr(r['origin']),tr(r['direction']),output=1)
            hp=rr['primID']>=0; labels=faces['id'][rr['primID'][hp]//2]; gold=r['mask'][hp]
            matches=int(np.sum(labels==gold));depth=r['depth'][hp];err=np.abs(depth-rr['tfar'][hp]*zcos[hp]); useful=(depth>0)&(depth<100)
            test.append({'axis_order':list(perm),'signs':list(signs),'ID_matches':matches,'source_hits':int(hp.sum()),'median_depth_error_m':float(np.median(err[useful])) if useful.any() else None,'depth_within_2cm':int(np.sum(err[useful]<.02))})
    summaries['semantic_orientation']=sorted(test,key=lambda x:-x['ID_matches'])[:3]
    summaries['color_depth_orientation']=sorted(test,key=lambda x:-x['depth_within_2cm'])[:3]
    return summaries
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('rays',type=Path);p.add_argument('out',type=Path);a=p.parse_args();res=run(a.source,a.rays);a.out.write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res))
