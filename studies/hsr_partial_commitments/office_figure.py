"""Create a native measured Office support figure with the registered RGB-verified witness."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon
from scipy.spatial import ConvexHull
from scipy.ndimage import distance_transform_edt

STUDIES=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STUDIES/'hsr_visual_witness'))
from geometry import load_pcd,planes,above,proposals


def main(args):
    records=json.loads(args.witness.read_text())['alternatives']
    chosen=next(v for v in records if v['old']==2 and v['date']==3 and v['room']=='Office' and
                v['name']=='025_mug' and v['classification'].get('two_disjoint_named'))
    assert chosen['header_sha256']=='d7f25baad22280e1493fbf24fbcd7fcb60631085ef64e8909e595b7ad2d86dc6'
    directory='Office/scene3';stem=directory+'/planes/0/merged_plane_clouds_ds002'
    with ZipFile(args.archive) as z:
        points,colors=load_pcd(z.read(stem+'.pcd'));spec=planes(z.read(directory+'/table.txt'))[0]
        labeldata=z.read(stem+'_GT.anno').decode()
    surfaces=proposals(points,colors,spec)
    ids=[chosen['physical'][x]['index'] for x in ('base','alternate')]
    assert ids==[1,9];measured=[surfaces[j] for j in ids]
    cn=np.stack([data[1] for data in measured]);distance=float(np.linalg.norm(cn[1]-cn[0]))
    assert abs(distance-.9153013838632035)<1.e-10
    names=('025_mug','001_chips_can');masks={}
    for line in labeldata.splitlines():
        parts=line.split()
        if parts and parts[0] in names and 'false' in line.lower().split():
            ix=np.unique([int(x) for x in parts[1:] if x.lower()!='false'])
            masks[parts[0]]=ix[np.isfinite(points[ix]).all(axis=1)]
    assert len(masks[names[0]])==2465 and len(masks[names[1]])==80
    fwd=(cn[1]-cn[0])/distance;side=np.array([-fwd[1],fwd[0]])
    ary=(points[:,:2]-cn[0])@np.stack([fwd,side]).T
    h=above(points,spec);xmin,xmax=-.18,1.09;ymin,ymax=-.26,.32
    retained=np.flatnonzero(np.isfinite(points).all(axis=1)&(h>=-.04)&(h<=.32)&
            (ary[:,0]>=xmin)&(ary[:,0]<=xmax)&(ary[:,1]>=ymin)&(ary[:,1]<=ymax))
    # Paint a top-down depth buffer. Each colored pixel comes from an original point.
    res=.0022;W=int(np.ceil((xmax-xmin)/res))+1;H=int(np.ceil((ymax-ymin)/res))+1
    screen=np.floor((ary[retained]-np.array([xmin,ymin]))/res).astype(int)
    address=screen[:,1]*W+screen[:,0]
    by_depth=np.argsort(h[retained],kind='stable')[::-1]
    _,unique=np.unique(address[by_depth],return_index=True)
    selected=by_depth[unique]
    rgb=np.full((H,W,3),.965)
    rgb[screen[selected,1],screen[selected,0]]=colors[retained[selected]]/255.
    # Render isolated measured points as small disks, without filling large holes.
    occupied=np.zeros((H,W),bool);occupied[screen[selected,1],screen[selected,0]]=True
    dpx,lookup=distance_transform_edt(~occupied,return_indices=True)
    near=(dpx>0)&(dpx<=1.5)
    rgb[near]=rgb[lookup[0][near],lookup[1][near]]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'pdf.fonttype':42,
                         'axes.linewidth':.5,'text.color':'#202124','savefig.facecolor':'white'})
    fig=plt.figure(figsize=(3.55,1.77))
    outer=fig.add_axes([0,0,1,1],frameon=False);outer.set_xlim(0,1);outer.set_ylim(0,1);outer.axis('off')
    left=fig.add_axes([.025,.212,.616,.51]);left.axis('off')
    left.imshow(rgb,origin='lower',extent=(xmin,xmax,ymin,ymax),aspect='equal',interpolation='none')
    ink='#242728';tints=('#E6AF14','#B52243')
    for idx,(obs,nm,cc) in enumerate(zip(measured,names,tints)):
        # Lines track the original native proposal hull. Filled author mask footprint
        # distinguishes verified named points from the wider proposed region.
        shape=ary[obs[0]]
        hull=ConvexHull(shape)
        left.add_patch(Polygon(shape[hull.vertices],closed=True,fill=False,edgecolor='white',linewidth=2.05,zorder=5))
        left.add_patch(Polygon(shape[hull.vertices],closed=True,fill=False,edgecolor=cc,linewidth=1.1,zorder=6))
        source=ary[masks[nm]];bound=ConvexHull(source)
        left.add_patch(Polygon(source[bound.vertices],closed=True,facecolor=cc,alpha=.31,edgecolor='none',zorder=5))
        xx=idx*distance
        left.plot([xx,xx],[-.153,-.035],ls=(0,(1.2,1.4)),lw=.65,color=ink,zorder=6)
        dx,dy=(-.07,.228) if idx==0 else (-.06,.228)
        left.annotate(('Mug','Chips can')[idx],(xx+.01,.015),(xx+dx,dy),ha='center',
                     va='center',fontsize=6.5,fontweight='bold',
                     bbox=dict(boxstyle='round,pad=.14',facecolor='white',edgecolor='none',alpha=.94),
                     arrowprops=dict(arrowstyle='-',color=cc,lw=.95,shrinkA=1,shrinkB=4),zorder=8)
    left.plot([0,distance],[-.16,-.16],color=ink,lw=.8,zorder=6)
    for xx in (0,distance):left.plot([xx,xx],[-.18,-.14],color=ink,lw=.8,zorder=6)
    left.text(distance/2,-.16,'0.915 m',ha='center',va='center',fontsize=6.5,fontweight='bold',
              bbox=dict(facecolor='white',edgecolor='none',pad=.7),zorder=7)
    left.set_xlim(xmin,xmax);left.set_ylim(ymin,ymax)
    outer.text(.028,.91,'Office · visit 3',fontsize=8.1,fontweight='bold')
    outer.text(.028,.79,'Native points · surface 0',fontsize=6.8)
    outer.plot([.663,.663],[.20,.91],color='#B8BEC0',lw=.6)
    outer.text(.695,.88,'Same 18 bytes',fontsize=7.7,fontweight='bold')
    outer.text(.695,.722,'Recorded old RGB',fontsize=6.3,color='#30383A')
    outer.scatter([.710],[.625],s=12,c=[tints[0]],marker='o',edgecolors='#51401B',linewidths=.35)
    outer.text(.738,.607,'Mug region',fontsize=6.6)
    outer.text(.695,.461,'Altered old RGB',fontsize=6.3,color='#30383A')
    outer.scatter([.710],[.366],s=13,c=[tints[1]],marker='s',edgecolors='#5F172C',linewidths=.35)
    outer.text(.738,.346,'Can region',fontsize=6.6)
    outer.add_patch(Rectangle((.026,.044),.947,.115,facecolor='#E9EFF0',linewidth=0))
    outer.text(.5,.102,'The certified support is surface 0.',ha='center',va='center',fontsize=7.25,fontweight='bold')
    args.directory.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.directory/'office-mug.pdf',dpi=420,metadata={'Title':'One certified support, two measured objects',
                'Author':'Original data: Edith Langer, TU Wien. Figure generated from ObChange, CC BY 4.0.'})
    fig.savefig(args.directory/'office-mug.png',dpi=330)
    meta=dict(native_dataset_doi='10.48436/y3ggy-hxp10',native_points=len(points),crop_points=len(retained),plotted_native_pixels=len(selected),
              original_proposal=ids[0],alternate_proposal=ids[1],separation_m=distance,
              reference_sizes=[len(masks[k]) for k in names],strict_header_sha256=chosen['header_sha256'],
              old_card_points=chosen['source_points'],registered_surface=chosen['certified_support'],
              case_target_points=[len(set(measured[i][0])&set(masks[names[i]])) for i in range(2)])
    args.audit.write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','witness','directory','audit'):p.add_argument(k,type=Path)
    main(p.parse_args())
