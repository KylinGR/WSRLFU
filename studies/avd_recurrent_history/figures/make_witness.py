"""Verify and draw one physically distinct, greedy-reachable pair of camera histories."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.io import loadmat

ACTIONS = ('report','forward','backward','left','right','rotate_ccw','rotate_cw')
COLORS = {'144':'#226a64','121':'#a26421','133':'#273749','154':'#26559c'}
GREY='#9aa4af'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inspect(args):
    examples=json.loads(args.examples.read_bytes())['policy_reachable']
    def distinct(row):
        return len({r['frame'] for r in row['records']} | {row['current_frame'],row['same_successor']})==4
    def area(row):
        return max((b[2]-b[0])*(b[3]-b[1]) for r in row['records'] for b in r['source_boxes'])
    candidates=[r for r in examples if distinct(r)]
    example=sorted(candidates,key=lambda r:(-area(r),r['room'],r['target'],r['current_frame']))[0]
    room=example['room'];target=example['target'];common=example['current_frame'];nxt=example['same_successor']
    root=args.data/room;annotation_path=root/'annotations_new.json'
    entries=json.loads(annotation_path.read_bytes())
    raw_pose=loadmat(args.poses,squeeze_me=True,struct_as_record=False)
    poses={x.image_name:x for x in raw_pose['image_structs']}
    frames=[x['frame'] for x in example['records']]+[common,nxt]
    raw=json.loads(args.rows.read_bytes())[room+'/'+str(target)]
    qrows=[]
    for old,arrive,q1,q2 in raw:
        if arrive != common:continue
        a1=ACTIONS[int(np.argmax(q1))];a2=ACTIONS[int(np.argmax(q2))]
        bit=bool(entries[old]['faster_rcnn_proposals'][2][target-1])
        if a1=='report' or entries[old][a1]!=common or bit!=example['prior_detector_bit']:continue
        assert a2!='report' and entries[common][a2]==nxt
        qrows.append(dict(old=old,prior_action=a1,prior_q=q1,current_action=a2,current_q=q2,prior_detector_bit=bit))
    assert {r['old'] for r in qrows}==set(frames[:2]) and len(qrows)==example['candidate_source_count']==2
    assert len(examples)==67 and len(candidates)==14
    assert room=='Home_010_1' and target==2
    assert [int(n[5:11]) for n in frames]==[144,121,133,154]
    assert example['prior_detector_bit'] is True
    meta={}
    for name in frames:
        a=entries[name];p=poses[name]
        moves={k:a[k] for k in ACTIONS[1:] if a[k] and a[k]!=name}
        for action,dest in moves.items():
            key=action if action.startswith('rotate') else 'translate_'+action
            assert getattr(p,key)==dest
        boxes=a['bounding_boxes']
        assert all(0<=b[0]<b[2]<=1920 and 0<=b[1]<b[3]<=1080 for b in boxes)
        assert int(name[5:11])==int(p.image_id)
        feat=root/'bottleneck'/(name[:-4]+'.npy')
        meta[name]=dict(index=int(p.image_id),cluster=int(p.cluster_id),world_pos=p.world_pos.tolist(),
                        scaled_pos=p.scaled_world_pos.tolist(),direction=p.direction.tolist(),camera=int(p.camera_id),
                        boxes=boxes,moves=moves,feature_sha256=sha(feat),feature_shape=list(np.load(feat).shape))
    for r in example['records']:
        m=meta[r['frame']]
        assert [b for b in m['boxes'] if b[4]==target]==r['source_boxes']
        assert m['feature_sha256']==r['archive_feature_sha256']
    assert len(set(meta[common]['moves'].values()))==example['legal_successors']==5
    return dict(scene=room,target_id=target,frames=frames,source=meta,greedy_rows=qrows,legal=example['legal_successors'],
                selected_from=[len(examples),len(candidates)],source_files=dict(annotation_sha=sha(annotation_path),
                pose_sha=sha(args.poses),rows_sha=sha(args.rows),examples_sha=sha(args.examples)))


def draw(v,out):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False})
    fig=plt.figure(figsize=(7.0,3.03))
    gs=fig.add_gridspec(2,2,width_ratios=[1,1.45],hspace=.55,wspace=.22,left=.04,right=.98,bottom=.12,top=.83)
    frames=v['frames'];meta=v['source']
    fig.text(.04,.94,'a   Syrup bottle in earlier views',weight='bold',va='center',fontsize=11)
    fig.text(.51,.94,'b   Recorded poses and chosen moves',weight='bold',va='center',fontsize=10.2)
    for j,n in enumerate(frames[:2]):
        ax=fig.add_subplot(gs[j,0]); ax.set_aspect('equal',adjustable='box'); ax.set_anchor('W')
        ax.set_xlim(-4,1924); ax.set_ylim(1084,-4); ax.axis('off')
        ax.add_patch(Rectangle((0,0),1920,1080,facecolor='#f8f9fa',edgecolor='#516071',lw=1))
        for x0,y0,x1,y1,cls,*_ in meta[n]['boxes']:
            yes=cls==v['target_id']
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor='#a9d6cd' if yes else 'none',
                                   edgecolor=COLORS['144'] if yes else GREY,lw=1.4 if yes else .8))
        text='Target box present' if j==0 else 'No target box'
        ax.text(1.07,.57,text,transform=ax.transAxes,fontsize=9.1,va='center',weight='bold',color=COLORS[str(meta[n]['index'])])
        ax.text(1.07,.30,'View '+str(meta[n]['index']),transform=ax.transAxes,fontsize=8.5,va='center')
    ax=fig.add_subplot(gs[:,1]);ax.set_aspect('equal');ax.axis('off');ax.set_xlim(-1.45,.69);ax.set_ylim(-1.18,.94)
    origin=np.array(meta[frames[2]]['world_pos'])[[0,2]]
    forward=np.array(meta[frames[2]]['direction'])[[0,2]];forward/=np.linalg.norm(forward)
    transform=np.stack([np.array([forward[1],-forward[0]]),forward])
    unit=np.linalg.norm(np.array(meta[frames[3]]['world_pos'])[[0,2]]-origin)
    pts={str(meta[n]['index']):transform@(np.array(meta[n]['world_pos'])[[0,2]]-origin)/unit for n in frames}
    loc=[(-.17,.65),(-1.21,-1.10),(.16,-.18),(-1.40,.76)]
    titles=['144 · turn CCW','121 · move forward','133 · common view','154 · next view']
    def edge(a,b,col):
        ax.annotate('',xy=pts[b],xytext=pts[a],arrowprops={'arrowstyle':'-|>','lw':1.7,'color':col,'shrinkA':4.5,'shrinkB':5.3,'mutation_scale':10},zorder=2)
    edge('121','133',COLORS['121']);edge('133','154',COLORS['154'])
    for j,n in enumerate(frames):
        index=str(meta[n]['index']);p=pts[index];col=COLORS[index]
        heading=transform@np.array(meta[n]['direction'])[[0,2]]
        ax.plot([p[0],p[0]+.16*heading[0]],[p[1],p[1]+.16*heading[1]],color=col,lw=1.1,zorder=3)
        shape=['^','o','s','D'][j]
        ax.scatter(*p,s=31,marker=shape,c=col,edgecolor='white',linewidths=.55,zorder=5)
        ax.annotate(titles[j],xy=p,xytext=loc[j],fontsize=8.4,color=col,va='center',weight='bold',
                    arrowprops=dict(arrowstyle='-',lw=.6,color=col,shrinkA=1,shrinkB=5))
    ax.text(-.90,.15,'Move left',fontsize=8.4,color=COLORS['154'],weight='bold',rotation=-27,ha='left',va='top')
    fig.text(.04,.035,'Source image plane, 1920 × 1080 px. Gray outlines mark other labeled objects.',fontsize=8.0,color='#465464')
    fig.savefig(out/'recurrent-witness.pdf',dpi=300,metadata={'Title':'Two recorded camera histories with a common next movement','CreationDate':None,'ModDate':None})
    fig.savefig(out/'recurrent-witness.png',dpi=300)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','poses','rows','examples','out'):p.add_argument(k,type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    case=inspect(a);(a.out/'verification.json').write_text(json.dumps(case,indent=2,sort_keys=True)+'\n');draw(case,a.out)
