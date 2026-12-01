"""Label-free PCD proposals and descriptors. No annotation I/O is implemented here."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from matplotlib.colors import rgb_to_hsv


def load_pcd(data):
    head,body=data.split(b"DATA binary\n",1)
    fields=dict(line.split(" ",1) for line in head.decode().splitlines() if " " in line)
    n=int(fields["POINTS"])
    if (fields["FIELDS"].split()[:7]!=["x","y","z","rgb","normal_x","normal_y","normal_z"]
            or fields["FIELDS"].split()[7:] not in (["curvature"],["scalar_curvature"])
            or fields["SIZE"].split()!=["4"]*8 or fields["COUNT"].split()!=["1"]*8):
        raise ValueError("Unsupported PCD layout")
    if not (len(body)>=32*n and not any(body[32*n:])):
        raise ValueError("Unexpected PCD payload")
    a=np.frombuffer(body,count=n*8,dtype="<f4").reshape(n,8)
    color=a[:,3].view("<u4")
    rgb=np.column_stack([((color>>shift)&255) for shift in (16,8,0)]).astype(np.uint8)
    return a[:,:3].astype(float),rgb


def planes(data):
    vec=r"\s*x:\s*([^\s]+)\s+y:\s*([^\s]+)\s+z:\s*([^\s]+)"
    parsed=[]
    for text in data.decode().split("center:")[1:]:
        center,height,remainder=re.split(r"\s*height:\s*|\s*points:\s*",text,maxsplit=2)
        points,plane=remainder.split("plane:")
        xyz=np.asarray(re.findall(vec,points),float)
        poly=ConvexHull(xyz[:,:2])
        normal=np.asarray(re.search(vec,plane).groups(),float)
        assert abs(normal[2])>.5
        parsed.append((np.asarray(re.search(vec,center).groups(),float),float(height),normal,poly.equations))
    return parsed


def above(xyz,table):
    center,height,n,_=table
    return xyz[:,2]-height+(xyz[:,0]-center[0])*(n[0]/n[2])+(xyz[:,1]-center[1])*(n[1]/n[2])


def features(xyz,hsv,h):
    """A circular HSV histogram with an achromatic value channel and robust metric extents."""
    hue,sat,val=hsv.T
    neutral=sat<.16
    hbin=np.minimum((hue*12).astype(int),11)
    sb=(sat>.5).astype(int)
    vb=np.minimum((val*3).astype(int),2)
    chrom=np.bincount((hbin*2+sb)*3+vb,weights=(~neutral).astype(float),minlength=72).reshape(12,2,3)
    chrom=.68*chrom+.16*(np.roll(chrom,1,axis=0)+np.roll(chrom,-1,axis=0))
    gray=np.bincount(np.minimum((val*5).astype(int),4),weights=neutral.astype(float),minlength=5)
    hist=np.r_[chrom.ravel(),gray];hist=np.sqrt(hist/max(1.,hist.sum()))
    center=np.median(xyz[:,:2],axis=0)
    centered=xyz[:,:2]-center
    _,basis=np.linalg.eigh(centered.T@centered/len(centered))
    ext=np.diff(np.quantile(centered@basis,[.03,.97],axis=0),axis=0).ravel()
    ext=np.sort(ext)[::-1]
    z05,z95=np.quantile(h,[.05,.95])
    return center,hist,np.array([ext[0],ext[1],z95-z05,max(z95,.005)])


def proposals(xyz,rgb,table):
    h=above(xyz,table)
    eligible=np.isfinite(xyz).all(axis=1)&(h>=.012)&(h<=.45)
    ids=np.flatnonzero(eligible)
    for a,b,c in table[3]:
        ids=ids[xyz[ids,0]*a+xyz[ids,1]*b+c<=.08]
    if len(ids)<32:return []
    pos=xyz[ids];height=h[ids]
    hsv=rgb_to_hsv(rgb[ids].astype(float)/255.)
    cell=np.floor(pos[:,:2]/.0125).astype(int)
    cell-=cell.min(axis=0)
    col,row=cell.T+2
    width=col.max()+3;shape=(row.max()+3,width)
    pix=row*width+col
    colors=np.floor(hsv[:,0]*6).astype(int)%6
    colors=np.where(hsv[:,1]<.22,6+(hsv[:,2]>=.48),colors)
    masks=[height>=z for z in (.025,.055,.09)]
    masks.extend((height>=.025)&(colors==k) for k in range(8))
    keep=[]
    neighborhood=np.ones((3,3),bool)
    for use in masks:
        occ=np.bincount(pix[use],minlength=np.prod(shape)).reshape(shape)>=2
        comp,n=ndimage.label(ndimage.binary_closing(occ,structure=neighborhood),structure=neighborhood)
        for label,region in enumerate(ndimage.find_objects(comp),1):
            if region is None:continue
            rect=tuple(slice(max(0,s.start-1),min(dim,s.stop+1)) for s,dim in zip(region,shape))
            if max(s.stop-s.start for s in rect)>70:continue
            mask=ndimage.binary_dilation(comp[rect]==label,structure=neighborhood)
            if mask.sum()<4:continue
            rr,cc=rect
            these=np.flatnonzero((row>=rr.start)&(row<rr.stop)&(col>=cc.start)&(col<cc.stop))
            selection=these[mask[row[these]-rr.start,col[these]-cc.start]]
            if len(selection)<32:continue
            ix=ids[selection]
            center,hist,extent=features(pos[selection],hsv[selection],height[selection])
            if not (.018<=extent[0]<=.50 and extent[1]<=.45 and extent[2]>=.012):continue
            duplicates=False
            for prev,ct,_,_ in keep:
                if np.max(abs(ct-center))>.05 or min(len(prev),len(ix))/max(len(prev),len(ix))<.80:continue
                common=np.intersect1d(prev,ix,assume_unique=True).size
                if common/(len(prev)+len(ix)-common)>=.80:
                    duplicates=True;break
            if not duplicates:keep.append((ix,center,hist,extent))
    return keep


def run(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    summary={}
    for table in sorted(raw.glob("*/scene*/table.txt")):
        folder=table.parent
        room,visit=folder.relative_to(raw).parts
        specs=planes(table.read_bytes())
        file=out/room/(visit+".npz");file.parent.mkdir(exist_ok=True)
        centers=[];shapes=[];hists=[];numbers=[];indices=[];counts=[]
        for pc in sorted(folder.glob("planes/*/*.pcd"),key=lambda x:int(x.parent.name)):
            p=int(pc.parent.name);xyz,rgb=load_pcd(pc.read_bytes())
            for ix,ct,hist,ext in proposals(xyz,rgb,specs[p]):
                indices.append(ix.astype(np.int32));counts.append(len(ix));centers.append(ct)
                shapes.append(ext);hists.append(hist);numbers.append(p)
        np.savez_compressed(file,center=np.array(centers).reshape(-1,2),hist=np.array(hists).reshape(-1,77),
                            shape=np.array(shapes).reshape(-1,4),plane=np.array(numbers,int),
                            offsets=np.r_[0,np.cumsum(counts)].astype(int),ix=np.concatenate(indices) if indices else np.zeros(0,np.int32))
        summary[room+"/"+visit]={"supports":len(list(folder.glob("planes/*/*.pcd"))),"proposals":len(centers)}
        print(room,visit,len(centers),flush=True)
    (out/"coverage.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("raw",type=Path);ap.add_argument("output",type=Path)
    args=ap.parse_args();run(args.raw,args.output)
