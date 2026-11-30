"""Trace original Matterport semantic textures independently of Habitat's semantic sensor."""
from pathlib import Path
import argparse,csv,json
import numpy as np
import trimesh
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
def run(mesh,desc,rays):
    scene=trimesh.load_scene(mesh,process=False);vertices=[];faces=[];uvs=[];owners=[];images=[];nv=0
    for node in scene.graph.nodes_geometry:
        tr,name=scene.graph[node];g=scene.geometry[name]
        v=trimesh.transform_points(g.vertices,tr);f=g.faces;material=g.visual.material
        img=material.baseColorTexture
        if img is None:raise ValueError('An original semantic primitive has no label texture')
        images.append(np.asarray(img.convert('RGB')));owners.append(np.full(len(f),len(images)-1,dtype=np.int32))
        vertices.append(v);faces.append(f+nv);uvs.append(g.visual.uv);nv+=len(v)
    vx=np.ascontiguousarray(np.concatenate(vertices),dtype='f4');tri=np.ascontiguousarray(np.concatenate(faces),dtype='i4')
    uv=np.concatenate(uvs);owners=np.concatenate(owners)
    emb=EmbreeScene();keep=TriangleMesh(emb,vx,tri)
    r=np.load(rays);world=lambda x:np.ascontiguousarray(x[:,[0,2,1]]*np.array([1,-1,1]),dtype='f4')
    rh=emb.run(world(r['origin']),world(r['direction']),output=1);hit=rh['primID']>=0;prim=rh['primID'][hit]
    u,v=rh['u'][hit],rh['v'][hit];weights=np.column_stack((1-u-v,u,v));tex=(uv[tri[prim]]*weights[:,:,None]).sum(1)
    palette={}
    for line in list(csv.reader(desc.open()))[1:]:
        if len(line)>=2:palette[int(line[1],16)]=int(line[0])
    sampled=np.zeros(len(prim),dtype=int);interior=np.zeros(len(prim),dtype=bool)
    for iid,image in enumerate(images):
        wh=np.flatnonzero(owners[prim]==iid)
        if not len(wh):continue
        h,w=image.shape[:2];px=(np.floor(tex[wh,0]*w).astype(int)%w);py=(np.floor((1-tex[wh,1])*h).astype(int)%h)
        col=image[py,px].astype(int);key=(col[:,0]<<16)+(col[:,1]<<8)+col[:,2]
        sampled[wh]=np.array([palette.get(int(c),-1) for c in key])
        good=np.ones(len(wh),bool)
        for y in (-1,0,1):
            for x in (-1,0,1):good&=(image[(py+y)%h,(px+x)%w]==col).all(1)
        interior[wh]=good
    observed=r['mask'][hit];labeled=(sampled>=0);comparable=interior&labeled
    front=(rh['Ng'][hit]*world(r['direction'])[hit]).sum(1)<0
    strict=comparable&front
    return {'rays':len(hit),'surface_hits':len(prim),'source_labeled':int(labeled.sum()),'all_labeled_id_matches':int((observed[labeled]==sampled[labeled]).sum()),'uniform_3by3_source_labeled':int(comparable.sum()),'uniform_source_id_matches':int((observed[comparable]==sampled[comparable]).sum()),'distinct_matched_uniform_instances':len(np.unique(sampled[comparable&(observed==sampled)])),'unmapped_including_void':int((~labeled).sum()),'uniform_front_facing_source_labeled':int(strict.sum()),'matched_uniform_front_facing':int((observed[strict]==sampled[strict]).sum()),'uniform_conflicts_native_zero':int(((observed==0)&(observed!=sampled)&comparable).sum())}
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('mesh',type=Path);p.add_argument('descriptor',type=Path);p.add_argument('rays',type=Path);p.add_argument('out',type=Path);a=p.parse_args();j=run(a.mesh,a.descriptor,a.rays);a.out.write_text(json.dumps(j,indent=2)+'\n');print(j)
