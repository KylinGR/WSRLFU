"""Visual-only frozen COCO detections and ImageNet appearance. Store three compact frame records per visit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights,fasterrcnn_resnet50_fpn_v2
from acquire import HERE,PREV,guard,source
sys.path.insert(0,str(PREV))
from vision import rgb_tensor,frame_record,COCO_TARGETS,WEIGHT_SHA256,WEIGHT_NAME
import reference
OUT=Path(os.environ.get('LEARNED_VIEW_FEATURES','/tmp/semantic-learned-view-features'))
reference.CACHE=source.CACHE;reference.OUTPUT=OUT
def run(a):
    guard(a.part)
    visits=json.loads((HERE/'registry.json').read_text())[a.part][a.shard::a.shards]
    OUT.mkdir(parents=True,exist_ok=True)
    todo=[v for v in visits if not(OUT/(v['video_id']+'.npz')).is_file() or not(OUT/(v['video_id']+'.reference.json')).is_file()]
    ready=[v for v in todo if (source.CACHE/v['video_id']/'source.json').exists()]
    if not ready:return
    w=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1;backbone_w=ResNet18_Weights.IMAGENET1K_V1
    torch.backends.cudnn.benchmark=False;torch.set_num_threads(1)
    detector=fasterrcnn_resnet50_fpn_v2(weights=w).eval().to(a.device)
    encoder=resnet18(weights=backbone_w);encoder.fc=torch.nn.Identity();encoder.eval().to(a.device)
    weights=Path(torch.hub.get_dir())/'checkpoints'
    assert hashlib.sha256((weights/WEIGHT_NAME).read_bytes()).hexdigest()==WEIGHT_SHA256
    assert hashlib.sha256((weights/'resnet18-f37072fd.pth').read_bytes()).hexdigest().startswith('f37072fd')
    cls={k:w.meta['categories'].index(v) for k,v in COCO_TARGETS.items()}
    transform=backbone_w.transforms()
    with torch.inference_mode():
        for visit in ready:
            vid=visit['video_id'];loc=source.CACHE/vid
            if not(OUT/(vid+'.npz')).exists():
                imgs=[rgb_tensor(loc/f'frame{i}.png',visit['sky_direction'],a.device) for i in range(3)]
                predictions=detector(imgs)
                embedding=encoder(torch.stack([transform(x) for x in imgs])).cpu().numpy()
                top=np.zeros((3,91),np.float32);counts=np.zeros_like(top);targetfeat=np.zeros((3,3,8),np.float32)
                target_boxes=np.full((3,3,4),np.nan,dtype=np.float32)
                for i,d in enumerate(predictions):
                    labels=d['labels'].cpu().numpy();sc=d['scores'].cpu().numpy();boxes=d['boxes'].cpu().numpy()
                    np.maximum.at(top[i],labels,sc);np.add.at(counts[i],labels,(sc>=.25).astype(np.float32))
                    H,W=imgs[i].shape[1:]
                    for j,k in enumerate(cls.values()):
                        idx=np.where(labels==k)[0]
                        if not len(idx):continue
                        idx=idx[np.argsort(-sc[idx],kind='stable')];x,y,X,Y=boxes[idx[0]]
                        target_boxes[i,j]=[x,y,X,Y]
                        targetfeat[i,j]=[sc[idx[0]],sc[idx[1]] if len(idx)>1 else 0,len(idx)/10,
                                         x/W,y/H,X/W,Y/H,(X-x)*(Y-y)/(W*H)]
                tmp=OUT/(vid+'.tmp.npz')
                np.savez_compressed(tmp,embedding=embedding.astype('float32'),top=top,counts=counts,target=targetfeat,box=target_boxes)
                tmp.replace(OUT/(vid+'.npz'))
            if not(OUT/(vid+'.reference.json')).exists():reference.extract(visit)
    print(a.part,'shard',a.shard,'wrote',len(ready),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('part',choices=('training','calibration','test'));p.add_argument('--device',default='cuda:0');p.add_argument('--shards',type=int,default=1);p.add_argument('--shard',type=int,default=0);run(p.parse_args())
