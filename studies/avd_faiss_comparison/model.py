"""Matched packet interfaces for full features, calibrated scalar codes and native FAISS ADC."""
from collections import Counter
import sys
from pathlib import Path
import numpy as np
import faiss
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'avd_learned_search'))
from optics import Gallery,codec,read
from prepare import GROUPS,ACTIONS
from search import next_move,STOP,OPEN


def cap(X,mean,dot,N,R,table_error=0):
    xnorm=np.linalg.norm(X,axis=1)[None,:]
    qnorm=np.linalg.norm(mean,axis=2)
    axis=np.divide(dot,qnorm,out=np.zeros_like(dot),where=qnorm>0)
    proj=np.divide(N*N+qnorm*qnorm-R*R,2*qnorm,out=np.zeros_like(qnorm),where=qnorm>0)
    guard=512*np.finfo(float).eps*(1+N*N+qnorm*qnorm+R*R)/np.maximum(2*qnorm,1e-10)
    axis_error=table_error/np.maximum(qnorm,1e-10)
    minimum=np.maximum(0,np.abs(proj)-guard)
    min_axis=np.maximum(0,np.abs(axis)-axis_error)
    width=np.sqrt(np.maximum(0,xnorm*xnorm-min_axis*min_axis)+2e-13)*np.sqrt(np.maximum(0,N*N-minimum*minimum)+2e-13)+xnorm*guard+np.abs(proj)*axis_error
    stable=qnorm>np.maximum(1e-10,1e-6*N)
    return (np.maximum(dot-table_error-xnorm*R,np.where(stable,axis*proj-width,-xnorm*N))-2e-13,
            np.minimum(dot+table_error+xnorm*R,np.where(stable,axis*proj+width,xnorm*N))+2e-13)


class OpticModel:
    def __init__(self,work,codebook,family,param,feature_loader=None):
        self.g=Gallery(work);self.family=family;self.param=param
        self.keys={int(obj):tuple(k for _,k in records) for obj,records in self.g.groups.items()}
        self.data={};self.sizes={};self.index=None;self.native_table_calls=0
        self.load=feature_loader if feature_loader else self.g.vectors.get
        self.dictionary_bytes=self.dictionary_wire=0
        if family=='pq':
            self.index=faiss.read_index(str(codebook));self.pq=self.index.pq
            assert self.index.is_trained and self.pq.nbits==8 and self.pq.M==param and self.pq.d==2048
            self.sequence=np.arange(param)
            serial=codebook.read_bytes();self.dictionary_bytes=len(serial);self.dictionary_wire=len(codec.wire(serial))
        for obj,keys in self.keys.items():
            Y=np.array([self.g.vectors.get(k) for k in keys]);gr={'Y':Y,'full_size':np.array([len(codec.wire(v.tobytes())) for v in Y])}
            if family=='scalar':
                packs=[codec.encode(v,param) for v in Y]
                header=[codec.parse(p[0],param) for p in packs]
                q,l,u,N,R=[np.stack([row[j] for row in header]) for j in range(5)]
                gr.update(q=q,l=l,u=u,N=N,R=R,plain=np.array([len(codec.wire(row[1])) for row in packs]),
                          cert=np.array([len(codec.wire(row[0])) for row in packs]))
            elif family=='pq':
                code=self.pq.compute_codes(Y);assert code.shape==(len(Y),param)
                q=np.asarray(self.pq.decode(code),dtype=float).reshape(len(Y),8,256)
                yr=Y.astype(float).reshape(len(Y),8,256)
                N=np.linalg.norm(yr,axis=2);R=np.linalg.norm(yr-q,axis=2)
                tail=np.stack((N,R),axis=2).astype('<f8')
                gr.update(code=code,q=q,N=N,R=R,plain=np.array([len(codec.wire(c.tobytes())) for c in code]),
                          cert=np.array([len(codec.wire(c.tobytes()+t.tobytes())) for c,t in zip(code,tail)]))
            self.data[obj]=gr
            for j,k in enumerate(keys):
                self.sizes[k]=(int(gr['full_size'][j]),int(gr['cert'][j]) if family!='full' else 0,int(gr['plain'][j]) if family!='full' else 0)

    def native(self,feat,obj,which):
        x=self.load(feat);Y=self.data[obj]['Y']
        if len(which)==len(Y):return np.clip(Y@x,-1,1)
        return np.array([np.clip(np.dot(Y[j],x),-1,1) for j in which])

    def read(self,feat,obj,certificate):
        x=self.load(feat);gr=self.data[obj];q=gr['q']
        if self.family=='pq':
            table=np.empty((self.param,256),'float32')
            self.pq.compute_inner_prod_table(faiss.swig_ptr(x),faiss.swig_ptr(table))
            self.native_table_calls+=1
            subdots=table[self.sequence,gr['code']]
            if not certificate:return np.clip(subdots.sum(axis=1,dtype=np.float64),-1,1)
            table_dots=subdots.reshape(len(q),8,self.param//8).sum(axis=2,dtype=np.float64)
        elif not certificate:
            return np.clip(q.reshape(len(q),-1) @ x.astype(float),-1,1)
        X=x.astype(float).reshape(8,256)
        if self.family=='pq':
            dot=table_dots
            gd=(2048//self.param)*2.0**-24
            err=(gd/(1-gd)+3e-7)*np.linalg.norm(X,axis=1)[None,:]*np.linalg.norm(q,axis=2)+1e-12
        else:
            dot=np.einsum('ijk,jk->ij',q,X);err=0
        low,high=cap(X,q,dot,gr['N'],gr['R'],err)
        if self.family=='scalar':
            xp=np.maximum(X,0);xn=np.minimum(X,0)
            box_low=np.einsum('ijk,jk->ij',gr['l'],xp)+np.einsum('ijk,jk->ij',gr['u'],xn)
            box_high=np.einsum('ijk,jk->ij',gr['u'],xp)+np.einsum('ijk,jk->ij',gr['l'],xn)
            low=np.maximum(low,box_low-2e-13);high=np.minimum(high,box_high+2e-13)
        err=codec.DOT_GAMMA*np.linalg.norm(x.astype(float))*np.linalg.norm(gr['N'],axis=1)+1e-7
        return np.maximum(-1,low.sum(axis=1)-err),np.minimum(1,high.sum(axis=1)+err)


def one(model,data,job,opts,mode,held,memo=None):
    scene,name,obj,frame=job;registry=model.keys.get(obj,());sign,track=opts
    visits=Counter();events=[];new=set();headers=set();readable=0
    for step in range(13):
        node=data[scene][frame];visits[frame]+=1;edges=node['edges'];p=node['proposals'].get(str(obj))
        exploratory=next_move(edges,visits,'forward') if step<12 else OPEN
        if not p or not p[2] or not registry:act=exploratory
        else:
            score,box,feature=p;readable+=1;middle=.5*(box[0]+box[2])
            pref='rotate_ccw' if middle<640 else ('rotate_cw' if middle>1280 else 'forward')
            following=next_move(edges,visits,pref) if step<12 else OPEN
            def act_at(sim):
                v=.5*(score+sim)
                return STOP if v>=sign else (following if v>=track else exploratory)
            if mode=='full':
                ids=tuple(range(len(registry)))
                new.update(set(registry)-held);held.update(registry)
                act=act_at(np.max(model.native(feature,obj,ids)))
            else:
                headers.update(registry);certificate=mode!='direct';key=(feature,obj,certificate)
                if memo is not None and key in memo:obs=memo[key]
                else:
                    obs=model.read(feature,obj,certificate)
                    if memo is not None:memo[key]=obs
                if not certificate:act=act_at(np.max(obs))
                else:
                    low,high=obs;low=low.copy();high=high.copy()
                    known=[j for j,k in enumerate(registry) if k in held]
                    if known:low[known]=high[known]=model.native(feature,obj,known)
                    while True:
                        a=low.max();b=high.max();vals=[a,b]
                        if a<=2*track-score<=b:vals.append(2*track-score)
                        if a<=2*sign-score<=b:vals.append(2*sign-score)
                        acts={act_at(v) for v in vals}
                        if len(acts)==1:act=acts.pop();break
                        if mode=='permanent':act=exploratory;break
                        eligible=[j for j,k in enumerate(registry) if k not in held]
                        assert eligible
                        j=max(eligible,key=lambda j:(high[j],-j));held.add(registry[j]);new.add(registry[j])
                        low[j]=high[j]=model.native(feature,obj,[j])[0]
        events.append([frame,act,p[1] if act==STOP else None])
        if act in (STOP,OPEN):break
        frame=act
    return events,headers,new,readable
