"""Native time in a Go2 inspection; policies see only signed replies and navigation pixels."""
import hashlib,itertools,json,os,sys,tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from registry import SEEDS,SIZES,trajectory_keys
HERE=Path(__file__).resolve().parent
ALIAS=HERE.parent/'rgb_alias_patrol'
sys.path.insert(0,str(ALIAS))
import native as original
from physical import mj,A_X,B_X,SIDE_X,SIDE_Y,END,T,Reader
from optics import features,decode,preview
original.BASE.update(SEEDS)
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def config(phase,i,wing,cargo):
    return original.spec(phase,i,wing,cargo,'fixed_optics')
def file_key(side,early,late,motor):return f'{"side" if side else "direct"}_{early}_{late}_{motor}'
class PricedPatrol(original.AliasScene):
    def phone(self,x,y,seconds):
        before=float(self.d.time);rail=float(self.d.qpos[self.rail])
        for _ in range(50*seconds):
            if self.fail:break
            self.step(self.hold(x,y))
        return [before,float(self.d.time),rail,float(self.d.qpos[self.rail])]
    def render_signature(self,camera,physical_open):
        self.render.update_scene(self.d,camera=camera)
        if not physical_open:
            scene=self.render.scene
            mat=self.d.cam_xmat[self.model.camera(camera).id].reshape(3,3)
            xyz=self.d.cam_xpos[self.model.camera(camera).id]-.35*mat[:,2]
            mj.mjv_initGeom(scene.geoms[scene.ngeom],mj.mjtGeom.mjGEOM_BOX,np.array([.5,.5,.015]),
                            xyz,mat.ravel(),np.array([.035,.035,.035,1.],np.float32))
            scene.ngeom+=1
        return self.render.render().copy()
    def terminal_panel(self,folder,keep):
        cam,pose,turned=self._audit_poses[-1]
        if not turned:return []
        saved=self.d.qpos.copy();self.d.qpos[:]=pose;mj.mj_forward(self.model,self.d)
        panel=[]
        for c in (0,1):
            for label,value in [('corrugated_carton',1-c),('green_drum',c)]:
                self.model.geom(label).rgba[3]=value
            self.render.enable_segmentation_rendering();self.render.update_scene(self.d,camera=cam)
            mm=self.render.render().copy()
            self.render.disable_segmentation_rendering()
            body=self.model.geom(('corrugated_carton','green_drum')[c]).id
            pix=int(np.count_nonzero((mm[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))&(mm[:,:,0]==body)))
            for opened in (0,1):
                photo=self.render_signature(cam,opened)
                if keep:Image.fromarray(photo).save(folder/f'panel_{c}_{opened}.png')
                panel.append(dict(cargo=c,open=opened,y=int(decode(features(photo))),
                                  eligible=bool(opened and pix>=20 and abs(pose[self.rail])<.1),
                                  pixel_count=pix if opened else 0,sha=digest(photo)))
        for label,value in [('corrugated_carton',1-self.sign),('green_drum',self.sign)]:
            self.model.geom(label).rgba[3]=value
        self.d.qpos[:]=saved;mj.mj_forward(self.model,self.d)
        return panel
    def execute(self,c,choose,read,charges,folder,keep=False):
        self.initialize(c)
        initial=self.capture(A_X,0.,'nearcam','initial',folder)
        ok=not self.fail and self.transfer(True) and self.walk(B_X) and self.walk_xy(B_X,.68)
        front=self.capture(B_X,.68,'farcam','front',folder) if ok else [0]*5
        t=float(self.d.time);self.release_time=t+c['lead'];side=None
        context='front';at=(B_X,.68)
        cache={};events=[];nroot=0;nside=0
        while True:
            action=choose(context,side,cache,nroot,nside)
            if action.startswith('read'):
                source=int(action[-1]);assert source not in cache and charges[int(context=='side')] is not None
                delay=charges[int(context=='side')]
                q=self.phone(*at,delay)
                cache[source]=int(read(source))
                events.append(dict(stage=context,a=action,value=cache[source],elapsed=q))
                if context=='front':nroot+=1
                else:nside+=1
                continue
            events.append(dict(stage=context,a=action,time=float(self.d.time)))
            if action=='side':
                assert context=='front'
                context='side';ok=ok and self.walk_xy(SIDE_X,SIDE_Y);at=(SIDE_X,SIDE_Y)
                f=self.capture(*at,'farcam','side',folder) if ok else None
                side=int(preview(f)) if f is not None else -1
                continue
            assert action in ('pass','wait','descend')
            break
        acquired=False
        if ok and action=='wait':
            self.until(*at,self.release_time+1.5)
            if not self.fail:self.capture(*at,'farcam','cargo',folder);acquired=True
        if ok:ok=not self.fail and self.walk_xy(B_X,0.)
        if ok and action=='descend':
            ok=self.transfer(False) and self.walk(A_X)
            if ok:
                self.until(A_X,0.,self.release_time+1.5)
                if not self.fail:self.capture(A_X,0.,'nearcam','cargo',folder);acquired=True
                ok=not self.fail and self.transfer(True)
        if ok:ok=self.walk(END['up'])
        self.mark('finish',bool(ok and not self.fail))
        self.audit_sources()
        panel=self.terminal_panel(folder,keep) if acquired else []
        start=self.receipts[0];terminal=next((r for r in self.receipts if r['kind']=='cargo'),None)
        served=bool(ok and not self.fail and Reader(T)([initial[0],initial[4],initial[2],initial[3]])==0 and start['turned'] and start['source_pixels'][2]>=20 and abs(start['rail']-1.68)<.1)
        if keep:
            np.savez_compressed(folder/'motion.npz',track=np.asarray(self.track,np.float32),rail=np.asarray(self.cart_log,np.float32))
        return dict(decision=t,elapsed=float(self.d.time)-t,front=int(preview(front)),side=side,served=served,reason=self.reason,
                    source=int(action=='wait') if action!='pass' else -1,terminal_rail=None if terminal is None else terminal['rail'],
                    terminal_time=None if terminal is None else terminal['time'],release=self.release_time,receipt=panel,
                    events=events,route=action,nav=[(r['kind'],r['raw_sha']) for r in self.receipts if r['kind']!='cargo'],
                    track=digest(np.asarray(self.track,np.float32)),carriage=digest(np.asarray(self.cart_log,np.float32)))
def boot():
    global SIM
    SIM=PricedPatrol()
def acquire(args):
    phase,i,g,side,r,s,motor=args
    key=file_key(side,r,s,motor)
    report=HERE/'native'/phase/f'{i:03}_{g}'/(key+'.json')
    if report.exists():return
    report.parent.mkdir(parents=True,exist_ok=True)
    def choose(ctx,sig,memo,nr,ns):
        if ctx=='front' and r and not nr:return 'read0'
        if ctx=='front' and side:return 'side'
        if ctx=='side' and s and not ns:return 'read1'
        return motor
    keep=phase=='dev'
    with tempfile.TemporaryDirectory() as tmp:
        directory=report.parent/key if keep else Path(tmp)
        directory.mkdir(parents=True,exist_ok=True)
        row=SIM.execute(config(phase,i,g,0),choose,lambda s:1,(r,s),directory,keep)
    row.update(layout=i,wing=g,root_delay=r,side_delay=s,side_path=side)
    t=report.with_suffix('.tmp');t.write_text(json.dumps(row,separators=(',',':'))+'\n');t.replace(report)
if __name__=='__main__':
    phase=sys.argv[1];assert phase in ('dev','fit','test')
    jobs=[(phase,i,g,*key) for i,g in itertools.product(range(SIZES[phase]),(0,1)) for key in trajectory_keys()]
    if phase=='dev':jobs=[('dev',0,0,True,0,0,'wait'),('dev',0,1,True,4,12,'descend')]
    with ProcessPoolExecutor(int(sys.argv[2]),initializer=boot) as pool:
        for k,_ in enumerate(pool.map(acquire,jobs)):
            if k%50==0:print(k,'/',len(jobs),flush=True)
