"""A purchased native RGB frame is the only input to inference. Reference masks are read separately."""
from pathlib import Path
import argparse,io,json,sys,hashlib
import numpy as np
from PIL import Image
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.transforms.functional import pil_to_tensor
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'robot_home_rgb'))
from vision import mask_receipt
from geometry import TRAIN
def get(f,loc):
    f.seek(loc[0]);b=f.read(loc[1])
    if len(b)!=loc[1]:raise IOError(loc)
    return b

class Sensor:
    def __init__(self,device):
        wt=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        self.cls=wt.meta['categories'].index('chair')
        self.net=fasterrcnn_resnet50_fpn_v2(weights=wt).eval().to(device);self.device=device
        torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    @torch.inference_mode()
    def read(self,raw):
        im=Image.open(io.BytesIO(raw)).convert('RGB').transpose(Image.Transpose.ROTATE_90)
        x=pil_to_tensor(im).to(self.device).float()/255
        d=self.net([x])[0];ids=torch.nonzero(d['labels']==self.cls).flatten()
        if len(ids):
            k=ids[d['scores'][ids].argmax()]
            score=float(d['scores'][k].cpu());rect=d['boxes'][k].cpu().tolist()
        else:score=0.;rect=None
        return dict(score=score,box=rect,rgb_sha256=hashlib.sha256(raw).hexdigest(),shape=[im.height,im.width])

def stage(a):
    j=json.loads(a.register.read_bytes())
    jobs=[q for q in j['jobs'] if (q['home'] in TRAIN)==(a.split=='train')][a.shard::a.shards]
    net=Sensor(a.device); result=[]
    with a.tar.open('rb') as f:
        for i,job in enumerate(jobs):
            obs={};gold={}
            for tag,node in job['views'].items():
                z=obs[tag]=net.read(get(f,node['im']))
                gold[tag]=mask_receipt(get(f,node['gold']),tuple(z['shape']))
            result.append(dict(id=job['id'],home=job['home'],path_m=job['path_m'],obs=obs,gold=gold))
    a.out.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=('train',));p.add_argument('register',type=Path);p.add_argument('tar',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--device',default='cuda:0')
    stage(p.parse_args())
