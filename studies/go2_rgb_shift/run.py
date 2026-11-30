"""Independent native missions under fixed, purely optical one-factor interventions."""
import argparse,hashlib,json,math,sys
from pathlib import Path
from xml.etree import ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'onboard_temporal_orders'))
from mission import Recorded,Order,OLD,merge
from atrium import mj
from source_alignment import crop
MODES=('normal','dim','texture','mount')
N=24
class Scene(Recorded):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        if mode in ('mount','texture'):
            root=ET.fromstring(self.xml)
            if mode=='mount':
                yaw=math.radians(8)
                for name,p in (('nearcam',12.),('farcam',36.)):
                    c=root.find(".//camera[@name='%s']"%name);tilt=math.radians(p)
                    x=[math.sin(yaw),-math.cos(yaw),0];y=[math.cos(yaw)*math.sin(tilt),math.sin(yaw)*math.sin(tilt),math.cos(tilt)]
                    c.set('xyaxes',' '.join(map(str,x+y)));c.set('pos','.095 .030 .23')
            else:
                asset=root.find('asset')
                for gname,c1,c2 in [('cargo_crate','.96 .46 .034','.48 .50 .47'),('blue_stencil','.035 .22 .95','.50 .51 .48')]:
                    ET.SubElement(asset,'texture',name='checker_'+gname,type='2d',builtin='checker',width='64',height='64',rgb1=c1,rgb2=c2)
                    ET.SubElement(asset,'material',name='surface_'+gname,texture='checker_'+gname,texrepeat='3 3',texuniform='false',specular='.0',shininess='.0')
                    geom=root.find(".//geom[@name='%s']"%gname);geom.attrib.pop('rgba');geom.set('material','surface_'+gname)
            self.render.close();self.xml=ET.tostring(root,encoding='unicode');self.model=mj.MjModel.from_xml_string(self.xml);self.d=mj.MjData(self.model);self.render=mj.Renderer(self.model,height=192,width=256)
        if mode=='dim':
            self.light_base=[getattr(self.model,'light_'+k).copy() for k in ('ambient','diffuse','specular')]
            head=self.model.vis.headlight
            for k in ('ambient','diffuse','specular'):getattr(head,k)[:]*=.25
    def reset(self,c):
        if self.mode=='dim':
            for k,a in zip(('ambient','diffuse','specular'),self.light_base):getattr(self.model,'light_'+k)[:]=a
        super().reset(c)
        if self.mode=='dim':
            for k in ('ambient','diffuse','specular'):getattr(self.model,'light_'+k)[:]*=.25
def config(i,w,test=True):
    base=1495200001 if test else 1495100001
    rng=np.random.default_rng(base+i);s=('blocked','open','edge_inner','edge_outer')[i%4]
    loc={'blocked':2.57,'open':4.33,'edge_inner':2.87,'edge_outer':3.00}[s];delta={'blocked':.04,'open':.18,'edge_inner':.12,'edge_outer':.12}[s]
    return dict(i=i,seed=base+i,world=w,old=w//2,new=w%2,stratum=s,shelf_x=float(loc+rng.uniform(-delta,delta)),height=(2.4,2.7,3.)[(i//4)%3],light=float(rng.uniform(.20,.97)),mu=float(rng.uniform(.73,.92)),offset=float(rng.uniform(-.025,.025)),yaw=float(rng.uniform(-.033,.033)))
def evaluate_mission(sim,i,w,target,folder,test):
    c=config(i,w,test);threshold=json.loads((OLD/'fit.json').read_bytes())['threshold'];plan=Order('selective',target,threshold)
    row,tr=sim.mission(c,plan,folder,predict=plan.read)
    for r,(cam,pose,turned) in zip(row['reads'],sim._audit_poses):
        r['source_votes']=[0,0]
        if not turned:continue
        im=np.array(Image.open(folder/(r['kind']+'.png')));assert hashlib.sha256(im.tobytes()).hexdigest()==r['sha']
        votes=crop(im);assert [int(z.sum()) for z in votes]==[r['feat'][1],r['feat'][0]]
        m=sim.model;sim.d.qpos[:]=pose;mj.mj_forward(m,sim.d);sim.render.enable_segmentation_rendering()
        sim.render.update_scene(sim.d,camera=cam);seg=sim.render.render().copy();sim.render.disable_segmentation_rendering()
        for b,name in enumerate(('blue_stencil','cargo_crate')):
            mask=(seg[:,:,0]==m.geom(name).id)&(seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))
            assert int(mask.sum())==r['audit_pixels_clear_occupied'][b]
            r['source_votes'][b]=int(np.count_nonzero(mask&votes[b]))
    signs=[plan.read(v['feat']) for v in row['reads']];now=signs[1] if len(signs)>1 else -1
    if len(signs)>2:now=merge(now,signs[2])
    row.update(config=c,mode=sim.mode,target=target,final_memory=[signs[0] if signs else -1,now],current_stability_20ms=[sim.lo,sim.hi,sim.n])
    folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'trace.npz',trajectory=tr)
    (folder/'mission.tmp').write_text(json.dumps(row,separators=(',',':'))+'\n');(folder/'mission.tmp').replace(folder/'mission.json')
sim=None
def group(job):
    global sim
    mode,i,test=job
    if sim is None or sim.mode!=mode:
        if sim is not None:sim.render.close()
        sim=Scene(mode)
    for w in (range(4) if test else (1,)):
        for t in (range(2) if test else (0,)):
            folder=H/('test_raw' if test else 'dev_raw')/mode/f'{i:03d}'/f'w{w}'/f't{t}'
            if (folder/'mission.json').exists() and (folder/'trace.npz').exists():continue
            evaluate_mission(sim,i,w,t,folder,test)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['dev','test']);p.add_argument('--workers',type=int,default=8);a=p.parse_args();test=a.phase=='test'
    if test:
        for row in (H/'freeze.sha256').read_text().splitlines():
            val,k=row.split('  ',1);assert hashlib.sha256((H/k).read_bytes()).hexdigest()==val,k
    jobs=[(m,i,test) for m in MODES for i in (range(N) if test else (1,))]
    with ProcessPoolExecutor(a.workers) as ex:
        for j,_ in enumerate(ex.map(group,jobs),1):
            if j%8==0:print(j,'/',len(jobs),'condition-layouts',flush=True)
