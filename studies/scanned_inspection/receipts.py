"""Form numerical paid observations and separately scored pixel-instance references."""
from hashlib import sha256
import numpy as np
from observer import CLASSES

ALIASES={
 'chair':{'chair','armchair','arm chair','dining chair','office chair','desk chair','rolling chair','rocking chair','folding chair','kitchen chair'},
 'sofa':{'sofa','couch','loveseat','loveseat sofa','sectional sofa'},
 'plant':{'plant','potted plant','indoor plant','potted house plant','house plant','plant in pot'},
 'tv':{'tv','television','tv screen','television screen','tv-screen','tv monitor'}
}
def canon(name):return name.lower().strip().replace('_',' ').replace('-',' ')
def encode(pred):
    out={}
    for name,(score,box) in pred.items():
        if box is None or score<.2:
            out[name]=0;continue
        tier=1 if score<.65 else 2 if score<.85 else 3
        region=min(2,int(3*(box[0]+box[2])/512))
        out[name]=1+3*(tier-1)+region
    return out

def gold(seg,categories):
    kept={}
    labels={canon(name):key for key,xs in ALIASES.items() for name in xs}
    ids,counts=np.unique(seg,return_counts=True)
    for id_,num in zip(ids,counts):
        key=labels.get(canon(categories.get(int(id_),'')))
        if key is None or num<64:continue
        ys,xs=np.where(seg==id_)
        box=list(map(int,(xs.min(),ys.min(),xs.max()+1,ys.max()+1)))
        kept.setdefault(key,[]).append([int(id_),int(num),box])
    return kept

def iou(a,b):
    iw=max(0,min(a[2],b[2])-max(a[0],b[0]));ih=max(0,min(a[3],b[3])-max(a[1],b[1]))
    inter=iw*ih
    return inter/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def receipt(rgb,seg,categories,pred,state,leg,blocked):
    ref=gold(seg,categories) if seg is not None else {};scores=encode(pred)
    localized={k:bool(pred[k][1] is not None and any(iou(pred[k][1],x[2])>=.35 for x in ref.get(k,[]))) for k in CLASSES}
    return {'pixels':sha256(rgb.tobytes()).hexdigest(),'segmentation':sha256(seg.tobytes()).hexdigest() if seg is not None else None,
            'pose':list(map(float,state.position))+[float(state.rotation.real),*map(float,state.rotation.imag)],
            'travel':leg,'blocked':blocked,'symbol':scores,'detector':pred,'source':ref,'localized':localized}
