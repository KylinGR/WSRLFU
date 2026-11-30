"""Whole-image frozen features of actually purchased native captures."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet18, ResNet18_Weights


def encode(root, bank, destination):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc=torch.nn.Identity()
    net.eval()
    keys=[]
    images={}
    for tree in bank:
        r=tree['pass']
        p=root/f"{r['i']:03d}"/f"{r['lead']}_{r['t']}"/'s_pass'
        row=[]
        for view in ['front','side']:
            fn=p/(view+'.png')
            if not fn.exists():
                assert all(not z['ok'] for z in tree.values()) and len({z['time'] for z in tree.values()}) == 1
                row.append('unavailable')
                continue
            content=fn.read_bytes()
            k=hashlib.sha256(content).hexdigest()
            if k not in images:images[k]=fn
            row.append(k)
        keys.append(row)
    unique=sorted(images)
    embedding={}
    center=np.array([.485,.456,.406],np.float32)[:,None,None]
    scale=np.array([.229,.224,.225],np.float32)[:,None,None]
    with torch.inference_mode():
        for off in range(0,len(unique),32):
            hashes=unique[off:off+32]
            chunk=[]
            for h in hashes:
                with Image.open(images[h]) as im:
                    pix=np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR),dtype=np.float32)
                chunk.append((pix.transpose(2,0,1)/255-center)/scale)
            array=net(torch.from_numpy(np.stack(chunk))).numpy()
            array/=np.linalg.norm(array,axis=1,keepdims=True)
            embedding.update(zip(hashes,array))
    embedding['unavailable']=np.zeros(512,dtype=np.float32)
    feats=np.array([[embedding[k] for k in ks] for ks in keys])
    np.savez_compressed(destination,features=feats,frame_hashes=np.asarray(keys))
    print(len(keys),'paired availability rows;',len(unique),'distinct images')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('bank',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args();encode(args.raw,json.loads(args.bank.read_bytes()),args.out)
