"""Score only the three preselected RGB images. All outputs are written in upright image coordinates."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from PIL import Image
import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.transforms.functional import pil_to_tensor

HERE=Path(__file__).resolve().parent
WEIGHT_NAME='fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth'
WEIGHT_SHA256='dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf'
COCO_TARGETS={'chair':'chair','sofa':'couch','toilet':'toilet'}
TURNS={'Up':None,'Left':Image.Transpose.ROTATE_270,
       'Down':Image.Transpose.ROTATE_180,'Right':Image.Transpose.ROTATE_90}

def rgb_tensor(path,sky,device):
    with Image.open(path) as im:
        if im.mode!='RGB':raise ValueError(f'Expected native RGB at {path}: {im.mode}')
        rgb=im.copy() if TURNS[sky] is None else im.transpose(TURNS[sky])
        return pil_to_tensor(rgb).to(device=device,dtype=torch.float32)/255.

def frame_record(pred,ids,width,height):
    labels=pred['labels'].detach().cpu()
    scores=pred['scores'].detach().cpu()
    boxes=pred['boxes'].detach().cpu()
    result={'score':{},'box':{}}
    for name,idx in ids.items():
        sel=(labels==idx).nonzero().flatten()
        if not len(sel):
            result['score'][name]=0.0;result['box'][name]=None
            continue
        j=int(sel[scores[sel].argmax()])
        score=float(scores[j])
        box=boxes[j].tolist()
        if not (math.isfinite(score) and .0<=score<=1 and 0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height):
            raise ValueError(f'Invalid {name} prediction: {score}, {box}, image {width}×{height}')
        result['score'][name]=score;result['box'][name]=box
    return result

def run(args):
    if args.shards<1 or not 0<=args.shard<args.shards:
        raise ValueError('Invalid shard')
    registry=json.loads(args.registry.read_text())
    visits=registry[args.split]
    if args.video_id:
        allowed={v['video_id'] for v in visits}
        if not set(args.video_id)<=allowed:raise ValueError('Video outside registered split')
        visits=[v for v in visits if v['video_id'] in args.video_id]
    visits=visits[args.shard::args.shards]
    args.outputs.mkdir(parents=True,exist_ok=True)
    done=[v for v in visits if (args.outputs/(v['video_id']+'.vision.json')).exists()]
    visits=[v for v in visits if v not in done]
    ready=[v for v in visits if all((args.frames/v['video_id']/f'frame{i}.png').is_file() for i in range(3))]
    missing=[v['video_id'] for v in visits if v not in ready]
    if missing and not args.ready_only:raise FileNotFoundError('Missing registered frames: '+', '.join(missing))
    if not ready:
        print(json.dumps(dict(split=args.split,existing=len(done),written=0,missing=missing)));return
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model=fasterrcnn_resnet50_fpn_v2(weights=weights).to(args.device).eval()
    weight_path=Path(torch.hub.get_dir())/'checkpoints'/WEIGHT_NAME
    if hashlib.sha256(weight_path.read_bytes()).hexdigest()!=WEIGHT_SHA256:raise RuntimeError('Unexpected visual-model weights')
    ids={k:weights.meta['categories'].index(v) for k,v in COCO_TARGETS.items()}
    with torch.inference_mode():
        for visit in ready:
            video=visit['video_id']
            images=[rgb_tensor(args.frames/video/f'frame{i}.png',visit['sky_direction'],args.device) for i in range(3)]
            predictions=model(images)
            rows=[frame_record(d,ids,im.shape[2],im.shape[1]) for d,im in zip(predictions,images)]
            output=args.outputs/(video+'.vision.json')
            tmp=output.with_name(output.name+f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(rows,separators=(',',':'),allow_nan=False)+'\n')
            tmp.replace(output)
    print(json.dumps(dict(split=args.split,existing=len(done),written=len(ready),missing=missing)))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--split',choices=('development','calibration','test'),default='development')
    parser.add_argument('--registry',type=Path,default=HERE/'registry.json')
    parser.add_argument('--frames',type=Path,default=Path('/tmp/semantic-arkit-frames'))
    parser.add_argument('--outputs',type=Path,default=Path('/tmp/semantic-arkit-outputs'))
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--video-id',nargs='+')
    parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--ready-only',action='store_true')
    run(parser.parse_args())
