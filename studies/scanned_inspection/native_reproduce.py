"""Start with authorized original Replica/HM3D sources and rerun native action selection in a new scratch directory."""
import argparse,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
from physical_amendment import TEST
from registry import TRAIN
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replica',type=Path,required=True,help='original Replica root with additional Habitat stage configurations')
    p.add_argument('--hm3d',type=Path,required=True,help='directory containing the three official example scans and scene configurations')
    p.add_argument('--work',type=Path,required=True,help='new private output folder')
    p.add_argument('--habitat-python',type=Path,required=True);p.add_argument('--detector-python',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--full-tree',action='store_true');a=p.parse_args()
    work=a.work.resolve();work.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',HABITAT_SIM_LOG='quiet',MAGNUM_LOG='quiet')
    hp=a.habitat_python.resolve();dp=a.detector_python.resolve();sock=work/'rgb-observer.sock'
    def native(script,*args):subprocess.run([str(hp),str(HERE/script),*map(str,args)],cwd=HERE,env=env,check=True)
    def stage(scene):
        if scene.startswith('hm3d:'):return a.hm3d.resolve()
        dest=work/'replica_source_frame'
        if not (dest/scene/'habitat/replica_stage.stage_config.json').exists():native('canonicalize.py',a.replica.resolve(),dest,scene)
        return dest
    def group(destination,scene,r):
        seed,n=r;native('inspect_scene.py',scene,stage(scene),sock,destination/scene,seed,n)
    with (work/'observer.log').open('w') as log:
        proc=subprocess.Popen([str(dp),str(HERE/'observer.py'),str(sock),'--device',a.device],env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                if sock.exists():break
                if proc.poll() is not None:raise RuntimeError('See observer.log')
                time.sleep(.5)
            if not sock.exists():raise RuntimeError('The local RGB observer did not initialize')
            fit=work/'fit.json';train=work/'training';test=work/'test'
            for scene,reg in TRAIN.items():group(train,scene,reg)
            native('service.py','fit',train,'--fit',fit)
            for scene,(seed,n) in TEST.items():native('service.py','live',train,'--fit',fit,'--scene',scene,'--base',stage(scene),'--socket',sock,'--out',test,'--seed',seed,'--count',n)
            native('evaluate.py',test,work/'results.json')
            native('audit.py',test,fit,work/'audit.json')
            if a.full_tree:
                for scene,reg in TEST.items():group(work/'full',scene,reg)
                native('full_tree_attribution.py',work/'full',test,fit,work/'attribution.json')
        finally:
            proc.terminate();proc.wait(timeout=30)
    official=json.loads((HERE/'results.json').read_bytes())['policies'];fresh=json.loads((work/'results.json').read_bytes())['policies']
    for name,rec in fresh.items():
        for k in ('supported','unsupported','paid_images','assigned'):
            if rec[k]!=official[name][k]:raise RuntimeError(f'New native run differs for {name}, {k}. Raw output retained at {work}.')
    print('All registered native policy counts matched.')
if __name__=='__main__':main()
