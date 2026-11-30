"""Frozen torchvision Faster R-CNN for paid RGB, with a local batch interface."""
import argparse
from multiprocessing.connection import Listener
import numpy as np

CLASSES=('chair','sofa','plant','tv')
COCO={'chair':'chair','sofa':'couch','plant':'potted plant','tv':'tv'}

def start(path,device):
    import torch
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
    weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    detector=fasterrcnn_resnet50_fpn_v2(weights=weights).to(device).eval()
    ids={c:weights.meta['categories'].index(name) for c,name in COCO.items()}
    with Listener(path,family='AF_UNIX') as listener:
        print('RGB detector ready.',flush=True)
        while True:
            conn=listener.accept()
            try:
                while True:
                    images=conn.recv()
                    if images is None:break
                    xs=[torch.from_numpy(im.copy()).permute(2,0,1).to(device).float().div_(255) for im in images]
                    with torch.inference_mode():
                        outputs=detector(xs)
                    out=[]
                    for raw in outputs:
                        pred={}
                        for c,idx in ids.items():
                            ix=torch.nonzero(raw['labels']==idx).flatten()
                            if len(ix):
                                k=ix[raw['scores'][ix].argmax()]
                                pred[c]=[float(raw['scores'][k]),raw['boxes'][k].cpu().tolist()]
                            else:pred[c]=[0.,None]
                        out.append(pred)
                    conn.send(out)
            except (EOFError,ConnectionResetError,BrokenPipeError):pass
            finally:conn.close()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('socket');p.add_argument('--device',default='cuda:0');a=p.parse_args();start(a.socket,a.device)
