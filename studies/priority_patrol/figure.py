"""Render native robot positions and show two real sampled branches of the locked simulation."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
from xml.etree import ElementTree as ET
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scene import Tower,mj,CENTER
from contracts import ORDERS,reply

HERE=Path(__file__).resolve().parent

def example():
    for p in sorted((HERE/'test_raw').glob('layout_*.json')):
        d=json.loads(p.read_bytes())
        short,long=(d['rows']['up_'+t] for t in ('pass','return'))
        if short['service'] and long['service'] and reply(short['receipts'],ORDERS['highest'])==3 and reply(short['receipts'],ORDERS['lowest']) is None and reply(long['receipts'],ORDERS['lowest'])==1:
            return p,d
    raise RuntimeError('no paired example met the predeclared illustration rule')

def render(d):
    config=d['config']
    s=Tower(config['height'])
    orig=s.mark
    poses=[]
    def mark(name,success=None):
        orig(name,success)
        if name=='dispatch':
            poses.append(s.d.qpos.copy())
    s.mark=mark
    row,_=s.patrol(config,'up','pass')
    assert row==d['rows']['up_pass']
    xml=ET.fromstring(s.xml)
    ET.SubElement(xml.find('asset'),'texture',name='sky',type='skybox',builtin='flat',rgb1='.93 .94 .94',rgb2='.93 .94 .94',width='256',height='1536')
    m=mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
    m.geom_pos[:]=s.model.geom_pos
    m.body_pos[:]=s.model.body_pos
    m.vis.global_.offwidth=620
    m.vis.global_.offheight=575
    m.vis.headlight.ambient[:]=[.50]*3
    m.vis.headlight.diffuse[:]=[.67]*3
    data=mj.MjData(m)
    mj.mj_setConst(m,data)
    data.qpos[:]=poses[0]
    mj.mj_forward(m,data)
    ren=mj.Renderer(m,height=575,width=620)
    cam=mj.MjvCamera();cam.type=mj.mjtCamera.mjCAMERA_FREE
    images=[]
    for center,az,el,dist in (([.8,0,config['height']],63,-4,12.1),([-1.00,0,2*config['height']+.43],84,-23,2.05)):
        cam.lookat[:]=center;cam.azimuth=az;cam.elevation=el;cam.distance=dist
        ren.update_scene(data,camera=cam);images.append(ren.render().copy())
    ren.close()
    return images

def main():
    results=json.loads((HERE/'results.json').read_bytes())
    path,d=example()
    short=d['rows']['up_pass'];long=d['rows']['up_return']
    images=render(d)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False,'text.color':'#172c39','axes.labelcolor':'#172c39','axes.edgecolor':'#647984'})
    fig=plt.figure(figsize=(9.3,3.05),facecolor='white')
    gs=GridSpec(1,3,figure=fig,width_ratios=(.94,.76,1.47),left=.03,right=.985,bottom=.30,top=.89,wspace=.16)
    for j,im in enumerate(images):
        ax=fig.add_subplot(gs[0,j]);ax.imshow(im);ax.axis('off')
        ax.set_title(('Three simulated landings','Go2 at dispatch')[j],fontsize=10,weight='bold',loc='left',pad=3)
    ax=fig.add_subplot(gs[0,2])
    col=('#156b72','#b9542f')
    with np.load(path.with_suffix('.npz')) as traces:
        for key,color,name in [('up_return',col[1],'Lowest first'),('up_pass',col[0],'Highest first')]:
            tr=traces[key]
            ax.plot(tr[:,0],tr[:,3],color=color,lw=2.1,label=name,alpha=.95)
    dispatch=next(e for e in short['events'] if e['event']=='dispatch')['time']
    ax.axvline(dispatch,ls=':',color='#546a76',lw=1.)
    ax.text(dispatch+1,.64,'Order arrives',transform=ax.get_xaxis_transform(),ha='left',fontsize=8)
    h=d['config']['height']
    ax.set(yticks=[.35,h+.35,2*h+.35],yticklabels=['L1','L2','L3'],xlabel='Mission time (s)',xlim=(0,long['seconds']+3),ylim=(-.15,2*h+.9))
    ax.yaxis.grid(True,alpha=.18)
    ax.set_title('If the robot passes its origin',fontsize=10,weight='bold',loc='left',pad=6)
    ax.legend(loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.34),fontsize=8,handlelength=1.25,columnspacing=1.)
    folder=HERE/'figures';folder.mkdir(exist_ok=True)
    for ext in ('png','pdf'):
        fig.savefig(folder/('priority_patrol.'+ext),dpi=220)
    plt.close(fig)
    out=dict(layout=d['config']['i'],world=d['config']['world'],height=h,dispatch=dispatch,stop_seconds=short['seconds'],
        return_seconds=long['seconds'],early_fields=short['receipts'],answer_highest=3,answer_lowest=1)
    (HERE/'figure_example.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    main()
