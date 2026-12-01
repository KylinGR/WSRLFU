"""Render and embed either geometric candidates or dated annotation cards in separate exports."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import Dinov2Model
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"hsr_visual_witness"))
from geometry import load_pcd


def views(xyz, rgb):
    images=[]
    for lateral, vertical, depth in ((0,1,2),(0,2,1),(1,2,0)):
        xy=xyz[:,[lateral,vertical]]
        lo,hi=np.quantile(xy,[.02,.98],axis=0)
        width=max(.03,np.max(hi-lo))*1.1
        coords=np.rint((xy-np.median(xy,axis=0))*(223/width)+111.5).astype(int)
        u,v=coords[:,0],223-coords[:,1]
        grid=np.full((224,224),-np.inf)
        im=np.full((224,224,3),127,dtype=np.uint8)
        order=np.argsort(xyz[:,depth],kind="stable")
        for i,j in ((-1,-1),(0,-1),(1,-1),(-1,0),(0,0),(1,0),(-1,1),(0,1),(1,1)):
            a,b=u[order]+i,v[order]+j
            ix=np.flatnonzero((a>=0)&(b>=0)&(a<224)&(b<224))
            a,b,sel=a[ix],b[ix],order[ix]
            keep=xyz[sel,depth]>=grid[b,a]
            a,b,sel=a[keep],b[keep],sel[keep]
            grid[b,a]=xyz[sel,depth]
            im[b,a]=rgb[sel]
        images.append(im)
    return images


class Encoder:
    def __init__(self,model):
        self.net=Dinov2Model.from_pretrained(model,local_files_only=True).cuda().eval()
        self.mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]

    @torch.inference_mode()
    def encode(self,records):
        images=np.stack(records).reshape(-1,224,224,3)
        data=torch.from_numpy(images).cuda().permute(0,3,1,2).float()/255.
        out=self.net(pixel_values=(data-self.mean)/self.std).last_hidden_state[:,0]
        f=torch.nn.functional.normalize(out,dim=-1).reshape(-1,3,384).mean(dim=1)
        return torch.nn.functional.normalize(f,dim=-1).cpu().numpy()


def run(mode, visual, weights, output):
    index=visual/("candidates" if mode=="proposals" else "evaluation")
    encoder=Encoder(weights)
    count=0
    for arch in sorted(index.glob("*/scene*.npz")):
        room=arch.parent.name; visit=arch.stem
        dst=output/mode/room/(visit+".npz");dst.parent.mkdir(exist_ok=True,parents=True)
        if dst.is_file():
            continue
        with np.load(arch) as inp:
            if mode=="proposals":
                surfaces=inp["plane"];ix=inp["ix"];off=inp["offsets"]
                masks=[ix[l:r] for l,r in zip(off,off[1:])]
            else:
                entries=json.loads(arch.with_suffix(".json").read_bytes())
                surfaces=[item["p"] for item in entries];masks=[inp[item["key"]] for item in entries]
        features=np.empty((len(masks),384),np.float32)
        pclouds=visual/"current_geometry"/room/visit/"planes"
        for plane in sorted(set(surfaces)):
            file=next((pclouds/str(plane)).glob("*.pcd"))
            xyz,rgb=load_pcd(file.read_bytes())
            selected=[i for i,p in enumerate(surfaces) if p==plane]
            for start in range(0,len(selected),12):
                batch=selected[start:start+12]
                photos=[views(xyz[masks[i]],rgb[masks[i]]) for i in batch]
                features[batch]=encoder.encode(photos)
        np.savez_compressed(dst,emb=features)
        count+=len(features)
        print(mode,room,visit,len(features),count,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["proposals","cards"])
    for n in ("visual","weights","out"):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.mode,a.visual,a.weights,a.out)
