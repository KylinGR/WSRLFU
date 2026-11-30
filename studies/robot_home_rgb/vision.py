"""Extract frozen RGB scores and independent reference receipts; label decoding never feeds the detector."""
import argparse
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.transforms.functional import pil_to_tensor
from observations import HERE, TRAIN, get_bytes

def mask_receipt(blob, shape):
    payload=blob.splitlines()
    i=next(i for i,l in enumerate(payload) if l.strip() and not l.startswith(b'#'))
    num=int(payload[i])
    labels=[l.split(None,1) for l in payload[i+1:i+1+num]]
    rows=payload[i+1+num:]
    matrix=np.fromstring(b' '.join(rows),dtype=np.int64,sep=' ').reshape(len(rows),-1)
    upright=np.rot90(matrix)
    if upright.shape==(shape[0],shape[1]+4):
        upright=upright[:,2:-2]
    if upright.shape!=shape:
        raise ValueError(('Mask/RGB shape mismatch',upright.shape,shape))
    chairs=[]
    registered_pixels=0
    for idx,name in labels:
        if re.sub(r'_\d+$','',name.decode().strip().lower())!='chair':
            continue
        y,x=np.nonzero((upright & (1<<int(idx)))!=0)
        registered_pixels+=len(x)
        if len(x)<256:
            continue
        x0,y0,x1,y1=int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)
        if x1-x0>=12 and y1-y0>=12:
            chairs.append([x0,y0,x1,y1,int(len(x))])
    n=int(np.count_nonzero(upright))
    state='P' if chairs else ('N' if registered_pixels==0 and n>=upright.size*.25 else 'I')
    return {'ref':state,'covered_px':n,'registered_chair_px':int(registered_pixels),'qualifying':chairs}

def run(args):
    if args.stage=='test':
        from policy import validate_lock
        validate_lock()
    groups=json.loads(args.index.read_text())['groups']
    groups=[g for g in groups if (g['home'] in TRAIN)==(args.stage=='train')]
    groups=groups[args.shard::args.shards]
    weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model=fasterrcnn_resnet50_fpn_v2(weights=weights).eval().to(args.device)
    cid=weights.meta['categories'].index('chair')
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    out=args.out.with_suffix('.tmp')
    with args.tar.open('rb') as f,out.open('w') as log,torch.inference_mode():
        for g in groups:
            imgs=[];refs=[]
            for oid,stamp,im,mask in g['views']:
                rgb=get_bytes(f,im)
                frame=Image.open(io.BytesIO(rgb)).convert('RGB').transpose(Image.Transpose.ROTATE_90)
                imgs.append(pil_to_tensor(frame).to(args.device).float()/255.)
                ref=mask_receipt(get_bytes(f,mask),(frame.height,frame.width))
                refs.append(dict(id=oid,stamp=stamp,rgb_sha256=hashlib.sha256(rgb).hexdigest(),**ref))
            predictions=model(imgs)
            for ref,d in zip(refs,predictions):
                ix=torch.nonzero(d['labels']==cid).flatten()
                if len(ix):
                    j=ix[d['scores'][ix].argmax()]
                    ref.update(score=float(d['scores'][j].cpu()),box=d['boxes'][j].cpu().tolist())
                else:
                    ref.update(score=0.,box=None)
            key={k:v for k,v in g.items() if k!='views'}
            log.write(json.dumps(dict(**key,views=refs),separators=(',',':'))+'\n')
    out.replace(args.out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('train','test'))
    p.add_argument('tar',type=Path);p.add_argument('index',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--device',default='cuda:0');p.add_argument('--shards',type=int,default=1);p.add_argument('--shard',type=int,default=0)
    run(p.parse_args())
