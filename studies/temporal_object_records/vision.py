"""Acquire old-home training data and fit a disjoint-home RGB predictor of signed visibility."""
from pathlib import Path
from collections import Counter
from io import BytesIO
import argparse, hashlib, json
import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from masks import ALIASES,parse,receipt
ROOT=Path(__file__).resolve().parent

def loadraw(f,ofs):
    off,n=ofs;f.seek(off);b=f.read(n);assert len(b)==n;return b
class RGB:
    def __init__(self):
        w=ResNet18_Weights.IMAGENET1K_V1
        self.device='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(1)
        self.net=resnet18(weights=w);self.net.fc=torch.nn.Identity();self.net.eval().to(self.device);self.transform=w.transforms()
    def feature(self,images):
        v=[self.transform(Image.open(BytesIO(b)).convert('RGB').transpose(Image.Transpose.ROTATE_90)) for b in images]
        with torch.inference_mode():return self.net(torch.stack(v).to(self.device)).float().cpu().numpy().astype('float64')

def train(tar,index):
    train=[r for r in json.loads(index.read_text())['groups'] if r['home']!='sarmis']
    assert len({r['home'] for r in train})==4
    features=[];values=[];names=list(ALIASES);dig=hashlib.sha256();net=RGB()
    with tar.open('rb') as f:
        for batch in range(0,len(train),24):
            images=[]
            for row in train[batch:batch+24]:
                obs=row['views'][row['cam_ids'].index(1)]
                image=loadraw(f,obs[2]);labels=loadraw(f,obs[3])
                dig.update(hashlib.sha256(image).digest());dig.update(hashlib.sha256(labels).digest())
                images.append(image);data=parse(labels)
                values.append([receipt(data,n)['state'] for n in names])
            features.extend(net.feature(images))
    F=np.array(features);A=np.array(values);scaler=StandardScaler().fit(F);F=scaler.transform(F)
    models={}
    for j,n in enumerate(names):
        labels=A[:,j];classes=np.unique(labels)
        if len(classes)==1:models[n]={'classes':classes.tolist(),'constant':int(classes[0])}
        else:
            est=LogisticRegression(C=1,max_iter=2000,solver='lbfgs').fit(F,labels)
            models[n]={'classes':est.classes_.tolist(),'coef':est.coef_.tolist(),'intercept':est.intercept_.tolist()}
    setup=dict(images=len(F),targets_requested=len(F)*len(names),homes=dict(Counter(r['home'] for r in train)),signs={n:{str(k):int(v) for k,v in Counter(A[:,j]).items()} for j,n in enumerate(names)},sha256_ordered_training_content=dig.hexdigest(),model=models,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist())
    (ROOT/'fit.json').write_text(json.dumps(setup,separators=(',',':'))+'\n')
def probs(fit,n,feat=None):
    if feat is None:
        h=fit['signs'][n];return {s:h.get(str(s),0)/fit['images'] for s in [-1,0,1]}
    m=fit['model'][n];out={-1:0.,0:0.,1:0.}
    if 'constant' in m:out[m['constant']]=1.;return out
    z=np.array(m['coef'])@((feat-fit['mean'])/fit['scale'])+m['intercept']
    if len(m['classes'])==2:
        pp=1/(1+np.exp(-z[0]));p=[1-pp,pp]
    else:
        p=np.exp(z-z.max());p=p/p.sum()
    out.update({s:float(a) for s,a in zip(m['classes'],p)})
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tar',type=Path);p.add_argument('index',type=Path);a=p.parse_args();train(a.tar,a.index)
