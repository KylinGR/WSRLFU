"""Express Replica's measured colored vertices in the same Y-up basis as its released navigation mesh."""
import argparse,json,os,shutil
from pathlib import Path
import numpy as np
BASE_DTYPE=np.dtype([('pos','<f4',3),('norm','<f4',3),('color','u1',3)])
def render_mesh(source,dest,semantic=False):
    with source.open('rb') as f:
        n=None
        while True:
            l=f.readline()
            if l.startswith(b'element vertex '):n=int(l.split()[-1])
            if l.strip()==b'end_header':break
        offset=f.tell()
    assert n
    tmp=dest.with_suffix('.pending');shutil.copyfile(source,tmp)
    table=np.memmap(tmp,dtype=BASE_DTYPE,mode='r+',offset=offset,shape=(n,))
    for field in ('pos','norm'):
        v=table[field];y=v[:,1].copy();v[:,1]=(-v[:,2] if semantic else v[:,2]);v[:,2]=(y if semantic else -y)
    table.flush();del table;tmp.replace(dest)
def prepare(src,dest,scene):
    source=src/scene; target=dest/scene; h=target/'habitat';h.mkdir(parents=True,exist_ok=True)
    for nm in ('mesh_semantic.ply','mesh_semantic.navmesh','info_semantic.json','sorted_faces.bin'):
        lf=h/nm
        if not lf.exists():lf.symlink_to((source/'habitat'/nm).resolve())
    rgb=target/'rgb_y_up.ply'
    if not rgb.exists():render_mesh(source/'mesh.ply',rgb)
    cfg=json.loads((source/'habitat/replica_stage.stage_config.json').read_bytes());cfg['render_asset']='../rgb_y_up.ply'
    sm=h/'physical_mesh_semantic.ply'
    if not sm.exists():render_mesh(source/'habitat/mesh_semantic.ply',sm,semantic=True)
    cfg['semantic_asset']=sm.name
    (h/'replica_stage.stage_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    catalog=dest/'replica.scene_dataset_config.json'
    if not catalog.exists():shutil.copyfile(src/'replica.scene_dataset_config.json',catalog)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('dest',type=Path);p.add_argument('scene');a=p.parse_args();prepare(a.source,a.dest,a.scene)
