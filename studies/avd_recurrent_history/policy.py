"""Read-only execution of Schmid et al.'s published 3-layer DRQN weights."""
from pathlib import Path
import json
import numpy as np
import torch

ACTIONS=(None,'forward','backward','left','right','rotate_ccw','rotate_cw')

class World:
    def __init__(self,data,name,target,device):
        path=Path(data)/name
        self.rows=json.loads((path/'annotations_new.json').read_bytes())
        self.names=sorted(self.rows)
        self.index={n:i for i,n in enumerate(self.names)}
        target_index=target-1
        views=[];inputs=[];proposals=[];available=[];successors=[];self.present=[];self.boxes=[]
        identifier=np.eye(33,dtype=np.float32)[target_index]
        for name in self.names:
            row=self.rows[name]
            p=row.get('faster_rcnn_proposals')
            if p is None:
                p=[[-1]*33,[-1]*33,[-1]*33,[0]*33,*([[-1]*33]*4)]
            views.append(np.load(path/'bottleneck'/(name[:-4]+'.npy')).reshape(-1))
            inputs.append(np.column_stack((identifier,*p[:4])).ravel())
            real=p[2][target_index]>0
            self.present.append(bool(real))
            bounds=tuple(int(p[j][target_index]) for j in range(4,8))
            self.boxes.append(bounds)
            if real:
                crop=name[:-4]+'_'+''.join(map(str,bounds))+'.npy'
                feature=np.load(path/'cropped_object_proposals_faster_rcnn_bottlenecks'/'0'/crop).reshape(-1)
            else:feature=np.zeros(2048,dtype=np.float32)
            proposals.append(feature)
            available.append([1,*[int(bool(row[a])) for a in ACTIONS[1:5]],1,1])
            successors.append([-1,*[self.index.get(row[a],self.index[name]) for a in ACTIONS[1:]]])
        self.successors=np.asarray(successors)
        self.features=tuple(torch.as_tensor(np.asarray(z),dtype=torch.float32,device=device) for z in (views,inputs,proposals,available))

class RecurrentPolicy:
    def __init__(self,weights,device='cuda'):
        self.device=device
        torch.backends.cuda.matmul.allow_tf32=False
        with np.load(weights,allow_pickle=False) as src:
            self.w={k:torch.as_tensor(src[k],device=device) for k in src}
    def dense(self,x,name):
        a='main/'+name+'/Variable'
        return x@self.w[a]+self.w[a+'_1']
    def encode(self,world):
        views,inputs,proposals,_=world.features
        clusters=[self.dense(views,'fc_layer_view_image').relu(),
                  self.dense(self.dense(inputs,'fc_layer_od_1').relu(),'fc_layer_od_2').relu(),
                  self.dense(proposals,'fc_layer_object_proposal').relu()]
        return self.dense(torch.cat(clusters,1),'fc_layer_before_rnn_1').relu()
    def step(self,encoded,allowed,state=None):
        x=encoded;out=[]
        for j in range(3):
            c,h=(torch.zeros_like(x),torch.zeros_like(x)) if state is None else state[j]
            stem=f'main_rnn/multi_rnn_cell/cell_{j}/lstm_cell/'
            i,g,f,o=(torch.cat((x,h),1)@self.w[stem+'kernel']+self.w[stem+'bias']).chunk(4,1)
            c=(f+1.).sigmoid()*c+i.sigmoid()*g.tanh();h=o.sigmoid()*c.tanh()
            out.append((c,h));x=h
        adv,value=self.dense(x,'fc_layer_after_rnn_1').relu().chunk(2,1)
        adv=self.dense(torch.cat((adv,allowed),1),'rl_layer_advantage')
        value=self.dense(value,'rl_layer_advantage_1')
        return value+adv-adv.mean(1,keepdim=True),out
