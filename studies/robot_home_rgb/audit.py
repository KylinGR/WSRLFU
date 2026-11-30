"""Independent source-frame, annotation, chronology and policy-table reconstruction. No study imports."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,hashlib,io,itertools,json,re,tarfile
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
def mask_read(blob,w,h):
    it=iter(blob.decode().splitlines());n=int(next(x for x in it if x.strip() and x[0]!='#'))
    cats=[next(it).split() for _ in range(n)]
    native=np.loadtxt(io.StringIO('\n'.join(it)),dtype=np.int64)
    pad=(int(native.shape[0])-h)//2
    assert native.shape==(h+2*pad,w) and pad in (0,2)
    if pad:
        native=native[pad:-pad,:]
    area=int((native!=0).sum());total=0;boxes=[]
    for k,cat in cats:
        if re.fullmatch(r'chair_\d+|chair',cat.lower()) is None:continue
        row,col=np.where((native//(2**int(k)))%2==1)
        total+=row.size
        if row.size<256:continue
        left,right=int(row.min()),int(row.max()+1)
        top,bottom=w-int(col.max()+1),w-int(col.min())
        if min(right-left,bottom-top)>=12:boxes.append([left,top,right,bottom,int(row.size)])
    s='P' if boxes else ('N' if total==0 and area*4>=w*h else 'I')
    return area,total,boxes,s

def overlaps(p,q):
    if p is None:return False
    dx=min(p[2],q[2])-max(p[0],q[0]);dy=min(p[3],q[3])-max(p[1],q[1])
    inter=max(0,dx)*max(0,dy)
    return inter>=.3*((p[2]-p[0])*(p[3]-p[1])+(q[2]-q[0])*(q[3]-q[1])-inter)

def audit(tar,receipts,results):
    rows=[json.loads(l) for l in receipts.read_text().splitlines()]
    got={(r['recording'],r['block']):r for r in rows}
    assert len(got)==len(rows);idx={};meta=[]
    with tarfile.open(tar,'r:') as tf:
        for m in tf:
            if not m.isfile():continue
            p=Path(m.name)
            if len(p.parts)>=4 and p.parts[2].split('-')[0] in ('pare','sarmis','rx2'):
                idx[m.name]=(m.offset_data,m.size)
                if p.name.endswith('_labelled.txt'):meta.append(m.name)
    f=tar.open('rb')
    def raw(name):
        pos,size=idx[name];f.seek(pos);return f.read(size)
    allkeys=set()
    for name in meta:
        folder=name[:-4];last=-10**30;count=0
        lines=[x.split() for x in raw(name).decode().splitlines() if x.strip() and not x.startswith('#')]
        ids={int(a[0]):a for a in lines if len(a)==9 and a[1].startswith('RGBD_')}
        for b in sorted({(i-1)//4 for i in ids}):
            quat=[ids.get(i) for i in range(4*b+1,4*b+5)]
            if any(v is None for v in quat) or len({v[1] for v in quat})!=4:continue
            if any(folder+'/'+a[0]+ext not in idx for a in quat for ext in ('_labels.txt','_intensity.png')):continue
            times=[int(a[-1]) for a in quat];t=max(times)
            if max(times)-min(times)>1500000 or t<last+10000000 or count==60:continue
            key=folder,b;allkeys.add(key);r=got[key]
            assert t==r['anchor']
            for direction,v in zip(r['cam_ids'],r['views']):
                a=next(a for a in quat if a[1]=='RGBD_'+str(direction))
                assert v['id']==int(a[0]) and v['stamp']==int(a[-1])
            last=t;count+=1
    assert allkeys==set(got)
    obs=defaultdict(Counter);det=defaultdict(lambda:defaultdict(Counter))
    for r in rows:
        for v in r['views']:
            prefix=r['recording']+'/'+str(v['id'])
            bl=raw(prefix+'_intensity.png');assert hashlib.sha256(bl).hexdigest()==v['rgb_sha256']
            im=Image.open(io.BytesIO(bl));assert im.mode=='RGB';w,h=im.size
            ar,n,bs,q=mask_read(raw(prefix+'_labels.txt'),w,h)
            assert (ar,n,sorted(bs),q)==(v['covered_px'],v['registered_chair_px'],sorted(v['qualifying']),v['ref'])
            obs[r['home']][q]+=1
            for threshold in (.25,.5,.75,.9):
                if v['score']>=threshold:
                    supported=any(overlaps(v['box'],b) for b in bs)
                    bucket='supported' if supported else ('reference_indeterminate' if q=='I' else 'unmatched')
                    for name in ('pooled',r['home']):det[name][str(threshold)][bucket]+=1
    f.close()
    fit=json.loads((HERE/'fit.json').read_text())['policies'];fit['unknown']={}
    stats=json.loads(results.read_text())['policies'];report={}
    for name,settings in fit.items():
        q=Counter();spent=0;loss=0
        for r in rows:
            trace=[];state=['-']*4
            if name=='unknown':act='unknown'
            elif name=='threshold':
                act='no'
                for j in settings['order']:
                    trace.append(j)
                    if r['views'][j]['score']>=settings['threshold']:act=f'yes{j}';break
            else:
                while True:
                    act=settings['table'][''.join(state)]
                    if not act.startswith('buy'):break
                    j=int(act[-1]);assert j not in trace
                    trace.append(j);score=r['views'][j]['score'];state[j]=str(sum(score>=thresh for thresh in (.05,.25,.75)))
            ref={v['ref'] for v in r['views']}
            truth='P' if 'P' in ref else 'N' if ref=={'N'} else 'I'
            if act=='unknown':ans='unknown'
            elif truth=='I':ans='indeterminate'
            elif act=='no':
                ans='wrong' if truth!='N' else 'supported' if len(trace)==4 else 'coincidental'
            elif truth=='N':ans='wrong'
            elif act=='uncited_yes':ans='coincidental'
            else:
                j=int(act[-1]);assert j in trace;v=r['views'][j]
                ans='supported' if any(overlaps(v['box'],b) for b in v['qualifying']) else 'coincidental'
            q[ans]+=1;spent+=len(trace);loss+=len(trace)+dict(supported=0,coincidental=20,wrong=20,unknown=6,indeterminate=6)[ans]
        assert dict(q)==stats[name]['pooled']['status'] and abs(spent/len(rows)-stats[name]['pooled']['mean_reads'])<1e-10 and abs(loss/len(rows)-stats[name]['pooled']['loss_iou30_p20'])<1e-10
        report[name]={'reads':spent,'total_evidence_loss':loss,'outcome':dict(q)}
    answer={'quartets':len(rows),'raw_rgb_hashes_verified':4*len(rows),'raw_masks_independently_decoded':4*len(rows),
            'reference_camera_counts':obs,'same_camera_detector_diagnostics':det,'independent_policy_replay':report}
    (HERE/'source_audit.json').write_text(json.dumps(answer,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('tar','receipts','results'):p.add_argument(k,type=Path)
    a=p.parse_args();audit(a.tar,a.receipts,a.results)
