"""Perform actual RGB inference only on the frame next requested by a job. Reference data are absent from the controller."""
import gzip,hashlib,json
from pathlib import Path
import numpy as np
import joblib,torch
from torchvision.models import resnet18,ResNet18_Weights
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
from acquire import HERE,PREV,source
from model import CLASSES,predict_head
from lock_experiment import verify
import sys
sys.path.insert(0,str(PREV));from vision import rgb_tensor
def run():
    verify();settings=json.loads((HERE/'cutoffs.json').read_text());level=settings['context']['0.05']['provenance']
    ids=json.loads((HERE/'registry.json').read_text())['test'][:16]
    model=joblib.load(HERE/'observer.joblib');torch.backends.cudnn.benchmark=False;torch.set_num_threads(1);device='cuda:0'
    dw=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1;rw=ResNet18_Weights.IMAGENET1K_V1
    detect=fasterrcnn_resnet50_fpn_v2(weights=dw).eval().to(device)
    encoder=resnet18(weights=rw);encoder.fc=torch.nn.Identity();encoder.eval().to(device);pre=rw.transforms()
    cats=[dw.meta['categories'].index(k) for k in ('chair','couch','toilet')]
    raw_calls=0;rows=[]
    def buy(visit,i,j):
        nonlocal raw_calls
        p=source.CACHE/visit['video_id']/f'frame{i}.png'
        if not p.exists():return -1,-1.
        x=rgb_tensor(p,visit['sky_direction'],device);raw_calls+=1
        h,w=x.shape[1:];d=detect([x])[0];im=encoder(pre(x).unsqueeze(0)).cpu().numpy()
        labs=d['labels'].cpu().numpy();ss=d['scores'].cpu().numpy();bs=d['boxes'].cpu().numpy();cat=cats[j]
        maxi=np.zeros(91,np.float32);cnt=np.zeros_like(maxi);np.maximum.at(maxi,labs,ss);np.add.at(cnt,labs,(ss>=.25).astype(np.float32))
        target=np.zeros(8,np.float32);sel=np.flatnonzero(labs==cat);has=len(sel)>0
        if has:
            order=sel[np.argsort(-ss[sel],kind='stable')];x0,y0,x1,y1=bs[order[0]]
            target[:]=[ss[order[0]],ss[order[1]] if len(order)>1 else 0,len(order)/10,
                       x0/w,y0/h,x1/w,y1/h,(x1-x0)*(y1-y0)/(w*h)]
        feat=np.concatenate([target,maxi,np.log1p(cnt),model['pca'].transform(im)[0]]).reshape(1,-1)
        pos=float(predict_head(model['heads'][('context',j,'pos')],feat)[0]) if has else -1.
        neg=float(predict_head(model['heads'][('context',j,'neg')],feat)[0]);grade=int(np.floor(1000*max(pos,neg)))
        return (int(pos>neg) if grade>=level else -1),grade
    with torch.inference_mode():
        for visit in ids:
            for j,c in enumerate(CLASSES):
                for label,order in [('earliest',[0,1,2]),('latest',[2,1,0])]:
                    path=[];signs=[];grades=[];ans=None
                    if level!=1001:
                        for t in order:
                            s,g=buy(visit,t,j);path.append(t);signs.append(s);grades.append(g)
                            if s<0:break
                            if s>0:ans=t;break
                        else:ans=3
                    rows.append(dict(visit=visit['visit_id'],category=c,order=label,path=path,sign=signs,grades=grades,answer=ans))
    key=lambda x:(x['visit'],x['category'],x['order'])
    ref={}
    with gzip.open(HERE/'traces.jsonl.gz','rt') as f:
        for line in f:
            t=json.loads(line)
            if t['channel']=='context' and t['risk']=='provenance':ref[key(t)]=t
    wrong=[]
    for r in rows:
        t=ref[key(r)]
        if (r['path'],r['sign'],r['answer'])!=(t['path'],t['sign'],t['answer']):wrong.append({'online':r,'bank':t})
    out={'visits':len(ids),'questions':len(rows),'rgb_forwards':raw_calls,'priority_queries_needing_two_or_more':sum(len(q['path'])>=2 for q in rows),
         'registered_bank_disagreements':wrong,'traces':rows}
    (HERE/'live_check.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':run()
