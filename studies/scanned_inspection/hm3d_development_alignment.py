"""Match independent native depth to Matterport's original visual triangles on an unlabelled training scan."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
import trimesh
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
def main(a):
    s=trimesh.load_scene(a.mesh,skip_materials=True);mesh=s.to_geometry()
    emb=EmbreeScene();keep=TriangleMesh(emb,np.ascontiguousarray(mesh.vertices,dtype='f4'),np.ascontiguousarray(mesh.faces,dtype='i4'))
    r=np.load(a.rays);depth=r['depth']
    uv=np.asarray([(x,y) for y in range(7,256,16) for x in range(7,256,16)])
    zcos=1/np.sqrt(1+(((uv+.5-128)/(128/np.tan(np.deg2rad(40))))**2).sum(1))
    zcos=np.tile(zcos,len(depth)//len(zcos));stats=[]
    for perm in itertools.permutations((0,1,2)):
        for sign in itertools.product((-1,1),repeat=3):
            trans=lambda x:np.ascontiguousarray(x[:,perm]*sign,dtype='f4')
            rr=emb.run(trans(r['origin']),trans(r['direction']),output=1)
            good=(rr['primID']>=0)&(depth>0)&(depth<100);err=np.abs(depth[good]-rr['tfar'][good]*zcos[good])
            stats.append(dict(order=perm,sign=sign,hits=int(good.sum()),within_2cm=int((err<.02).sum()),median_error_m=float(np.median(err)) if len(err) else None))
    out=dict(development_rays=len(depth),geometry=s.bounds.tolist(),best_alignments=sorted(stats,key=lambda x:-x['within_2cm'])[:3]);a.out.write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('mesh',type=Path);p.add_argument('rays',type=Path);p.add_argument('out',type=Path);main(p.parse_args())
