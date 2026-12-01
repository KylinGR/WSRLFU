"""Draw the only same-command, opposite-visibility case with a further physical translation."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,Rectangle
import numpy as np

TEAL='#16665e';BROWN='#935021';INK='#24333c';SLATE='#657580'


def draw(args):
    geo=json.loads(args.geometry.read_bytes())['groups']
    choices=[s for s in geo if s['common_step_translates_station']]
    assert len(choices)==1
    w=choices[0];tf=next(s for s in json.loads(args.tf.read_bytes())['by_pair'] if s['arrival']==w['present_view']['frame'])
    assert all([r['command'] for r in h]==[3,3] for h in tf['native_pair_steps'])
    fig=plt.figure(figsize=(7.1,2.55),facecolor='white')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
    fig.text(.018,.94,'a',weight='bold',fontsize=12)
    fig.text(.055,.94,'The same command reaches the same view',weight='semibold',fontsize=8.7)
    fig.text(.53,.94,'b',weight='bold',fontsize=12)
    fig.text(.56,.94,'What appeared in the earlier frame?',weight='semibold',fontsize=8.7)
    ax=fig.add_axes([.035,.16,.45,.69]);ax.set_aspect('equal');ax.axis('off')
    past=w['old_views'];views=[*past,w['present_view'],w['next_view']]
    xyz=np.array([v['scaled_world_pos'] for v in views]);coords=xyz[:,[0,2]]-xyz[2,[0,2]]
    def edge(i,j,color,curvature=0):
        ax.add_patch(FancyArrowPatch(coords[i],coords[j],arrowstyle='-|>',mutation_scale=9,lw=1.7,
                    color=color,shrinkA=3,shrinkB=5,connectionstyle=f'arc3,rad={curvature}'))
    edge(0,2,TEAL,.11);edge(1,2,BROWN,-.15);edge(2,3,INK)
    for i,(color,text,dx,dy) in enumerate([(TEAL,'560  (A)',6,3),(BROWN,'572  (B)',6,-5),(INK,'599',7,0),(INK,'731',7,-2)]):
        ax.scatter(*coords[i],s=30,c=[color],edgecolor='white',linewidth=.8,zorder=4)
        ax.annotate(text,coords[i],xytext=(dx,dy),textcoords='offset points',size=8.2,color=color,weight='semibold',va='center')
    ax.annotate('LEFT',coords[2]+[70,245],xytext=(-14,0),textcoords='offset points',ha='right',color=SLATE,fontsize=7)
    ax.annotate('LEFT',(coords[2]+coords[3])*.5,xytext=(5,-4),textcoords='offset points',color=SLATE,fontsize=7)
    ax.set_xlim(min(coords[:,0])-140,max(coords[:,0])+210);ax.set_ylim(min(coords[:,1])-70,max(coords[:,1])+65)
    # The source coordinates use the publisher's scaled-world convention throughout.
    fig.text(.052,.083,'Measured camera centers in the horizontal plane',color=SLATE,size=7)
    for i,(source,color,desc) in enumerate(zip(past,(TEAL,BROWN),('A · frame 560','B · frame 572'))):
        bx=fig.add_axes([.555+i*.228,.39,.204,.38])
        pred=source['named_proposal_box'];px=(pred[0]+pred[2])/2;py=(pred[1]+pred[3])/2
        bx.set_xlim(px-84,px+84);bx.set_ylim(py+66,py-66)
        bx.set_aspect('equal');bx.set_xticks([]);bx.set_yticks([]);bx.set_facecolor('#f8f9f9')
        for spine in bx.spines.values():spine.set_color('#bdc8cc');spine.set_linewidth(.65)
        def rect(v,c,style):
            x,y,X,Y=v;bx.add_patch(Rectangle((x,y),X-x,Y-y,fill=False,ec=c,lw=1.15,ls=style))
        rect(pred,SLATE,'--')
        for box in source['named_boxes']:rect(box['xyxy'],TEAL,'-')
        bx.set_title(desc,fontsize=8.3,color=color,weight='semibold',loc='left',pad=4)
        status='Tuna box: 24 × 12 px' if source['named_boxes'] else 'No annotated tuna box'
        fig.text(.555+i*.228,.305,status,fontsize=7.3,color=color)
    fig.text(.555,.185,'Dashed: detector proposal',fontsize=7.25,color=SLATE)
    fig.text(.555,.107,'Solid: original target annotation',fontsize=7.25,color=TEAL)
    args.out.mkdir(exist_ok=True,parents=True)
    fig.savefig(args.out/'same-left-command.pdf',metadata={'Title':'Different earlier sightings under identical LEFT commands','CreationDate':None,'ModDate':None})
    fig.savefig(args.out/'same-left-command.png',dpi=300)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('geometry','tf','out'):p.add_argument(n,type=Path)
    draw(p.parse_args())
