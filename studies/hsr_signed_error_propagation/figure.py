"""Plot the two bought regions and the source-labeled baseball on the same dated scan."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hsr_visual_witness'))
from geometry import load_pcd,planes,proposals


def load_data(archive, date, plane, proposal, name):
    base=f'BigRoom/scene{date}/planes/{plane}/merged_plane_clouds_ds002'
    raw=archive.read(base+'.pcd')
    xyz,rgb=load_pcd(raw)
    spec=planes(archive.read(f'BigRoom/scene{date}/table.txt'))[plane]
    labels={}
    for row in archive.read(base+'_GT.anno').decode().splitlines():
        fields=row.split()
        if not fields or 'false' not in [f.lower() for f in fields]:continue
        ids=np.unique([int(x) for x in fields[1:] if x.lower()!='false'])
        ids=ids[np.isfinite(xyz[ids]).all(axis=1)]
        if len(ids)>=32:labels[fields[0]]=ids
    region=proposals(xyz,rgb,spec)[proposal][0] if proposal is not None else labels[name]
    center=np.median(xyz[region],axis=0)
    crop=np.flatnonzero(np.isfinite(xyz).all(axis=1)&(abs(xyz[:,0]-center[0])<=.10)&(abs(xyz[:,1]-center[1])<=.10)&(abs(xyz[:,2]-center[2])<=.18))
    local=xyz[crop]-center
    pix=1.65e-3;w=int(np.ceil(.20/pix))+1
    xy=np.floor((local[:,:2]+.10)/pix).astype(int);address=xy[:,1]*w+xy[:,0]
    zsort=np.argsort(-local[:,2],kind='stable')
    _,unique=np.unique(address[zsort],return_index=True);sel=zsort[unique]
    buf=np.full((w,w,3),.965);occupied=np.zeros((w,w),bool)
    buf[xy[sel,1],xy[sel,0]]=rgb[crop[sel]]/255.;occupied[xy[sel,1],xy[sel,0]]=True
    dist,nbr=distance_transform_edt(~occupied,return_indices=True)
    near=(dist>0)&(dist<=1.42);buf[near]=buf[nbr[0][near],nbr[1][near]]
    coords=xyz[region,:2]-center[:2]
    overlaps={k:len(np.intersect1d(region,v)) for k,v in labels.items() if len(np.intersect1d(region,v))}
    record=dict(source=base,sha256=hashlib.sha256(raw).hexdigest(),native_points=len(xyz),crop_points=len(crop),
                plotted_measured_cells=len(sel),selected_points=len(region),positive_mask_intersections=overlaps,
                object_mask_points=len(labels[name]) if name else None)
    return buf,coords[ConvexHull(coords).vertices],record


def main(a):
    items=[(5,1,4,None),(6,1,33,'008_pudding_box'),(6,5,None,'055_baseball')]
    ledger=json.loads(a.cases.read_bytes())
    case=next(x for x in ledger if (x['room'],x['anchor'],x['target'],x['original']['visit'])==('BigRoom',4,'055_baseball',5))
    with ZipFile(a.archive) as z:
        original=[load_data(z,*spec) for spec in items]
    s=[r for _,_,r in original]
    assert s[0]['sha256']==case['original']['pcd_sha256'] and s[1]['sha256']==case['without'][0]['before']['pcd_sha256']
    assert s[0]['selected_points']==220 and not s[0]['positive_mask_intersections']
    assert s[1]['selected_points']==201 and s[1]['positive_mask_intersections']=={'008_pudding_box':189} and s[1]['object_mask_points']==306
    assert s[2]['object_mask_points']==1113 and s[2]['positive_mask_intersections']=={'055_baseball':1113}
    assert case['route'][0]['after']['grade']=='open_witnessed' and case['appearance'][0]['after']['grade']=='wrong'
    assert case['route'][0]['opened'][0]==case['route'][0]['opened'][1]
    colors=['#ad6723','#ac2944','#176c60']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(6.2,1.52))
    fig.subplots_adjust(left=.007,right=.993,bottom=.12,top=.77,wspace=.06)
    titles=['Visit 5 · unconfirmed signature','Visit 6 · pudding box signed','Visit 6 · documented baseball']
    notes=['Surface 1','Surface 1','Surface 5']
    for i,((im,hull,_),ax) in enumerate(zip(original,axes)):
        ax.imshow(im,origin='lower',extent=(-.1,.1,-.1,.1),interpolation='nearest')
        ax.add_patch(Polygon(hull,closed=True,fill=False,edgecolor=colors[i],lw=1.5))
        ax.set_xlim(-.10,.10);ax.set_ylim(-.10,.10);ax.set_aspect('equal');ax.axis('off')
        ax.set_title(titles[i],pad=5,fontsize=8.2,weight='bold')
        ax.text(.0,-.08,notes[i],transform=ax.transAxes,fontsize=7,color='#3c474d',va='top')
        ax.plot([.040,.090],[-.087,-.087],color='white',lw=3);ax.plot([.040,.090],[-.087,-.087],color='#212326',lw=1.05)
        if i==0:ax.text(.093,-.075,'5 cm',ha='right',fontsize=6.9,color='black',bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=.1))
    fig.savefig(a.out.with_suffix('.pdf'),dpi=300,metadata={'Title':'An unsupported appearance became a wrong match on the next patrol','CreationDate':None,'ModDate':None})
    fig.savefig(a.out.with_suffix('.png'),dpi=300);plt.close(fig)
    a.audit.write_text(json.dumps(s,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','cases','out','audit'):p.add_argument(name,type=Path)
    main(p.parse_args())
