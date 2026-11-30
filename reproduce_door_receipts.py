"""Offline independent transfer proof for the two-preview native Go2 patrol."""
from pathlib import Path
import argparse,collections,gzip,hashlib,json,math,os,shutil,subprocess,sys,tempfile

R=Path(__file__).resolve().parent;D=R/'studies/door_probe_receipt_audit'
def rel(x,y):
    if isinstance(x,dict) and isinstance(y,dict):return x.keys()==y.keys() and all(rel(x[k],y[k]) for k in x)
    if isinstance(x,list) and isinstance(y,list):return len(x)==len(y) and all(rel(a,b) for a,b in zip(x,y))
    if type(x) in (int,float) and type(y) in (int,float):return math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-8)
    return x==y
def dump(p,obj):
    p.write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
def main():
    p=argparse.ArgumentParser();p.add_argument('--native-directory',type=Path,help='Path containing online_native/ or that online_native directory itself, extracted from the door-probe native archive.')
    arg=p.parse_args()
    for line in (R/'SHA256SUMS-DOOR-RECEIPTS').read_text().splitlines():
        h,n=line.split('  ',1);assert hashlib.sha256((R/n).read_bytes()).hexdigest()==h,n
    bundle=json.loads(gzip.decompress((D/'public_numbers.json.gz').read_bytes()))
    with tempfile.TemporaryDirectory(prefix='door-readout-certificate-') as tmp:
        work=Path(tmp);main=work/'studies/door_probe_patrol';main.mkdir(parents=True)
        audit=main.parent/D.name;shutil.copytree(D,audit)
        for n in ('fit_table','test_table','plans','results'):
            old=R/'studies/door_probe_patrol'/(n+'.json')
            if not old.is_file():
                raise FileNotFoundError(f"Install the main two-preview release table {old}")
            shutil.copy2(old,main/old.name)
        env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
        def command(argv):
            subprocess.run([sys.executable,*argv],cwd=audit,env=env,check=True,stdout=subprocess.PIPE)
        command(['audit.py','fit']);command(['audit.py','test']);command(['coupled_boundary.py'])
        for n in ('fit','test','coupled_boundary'):
            assert rel(json.loads((D/(n+'.json')).read_bytes()),json.loads((audit/(n+'.json')).read_bytes())),n
        fit=json.loads((audit/'fit.json').read_bytes());counts={}
        for prior,p in fit['priors'].items():
            result=collections.Counter()
            for r in bundle['online']:
                seen=[]
                for step in r['decisions']:
                    (_,f),*rest=step['observations'];k='/'.join(map(str,[f,*[v for pair in rest for v in pair]]))
                    rule=p['policy'][k];assert rule['action']==step['action'];seen.extend(rule['new'])
                    result['acquired_history_actions']+=1
                assert len(seen)==len(set(map(tuple,seen)))
                result['jobs']+=1;result['rows']+=len(seen);result['rare_models_unopened']+=all(pair[1]!=0 for pair in seen)
                a=r['declaration'];c=r['c']
                if a>=0:
                    assert a==c==r['obs'] and r['source_valid'] and len(r['terminal_sha'])==64
                    result['signed']+=1;result['signed_class_'+str(c)]+=1
                else:
                    result['unknown']+=1;result['unknown_class_'+str(c)]+=1
            counts[prior]=dict(result)
        assert counts==json.loads((D/'online_audit.json').read_bytes())
        if arg.native_directory:
            raw=arg.native_directory.resolve()
            if raw.name!='online_native':raw=raw/'online_native'
            assert raw.is_dir()
            os.symlink(raw,main/'online_native',target_is_directory=True)
            command(['online_audit.py'])
            assert json.loads((audit/'online_audit.json').read_bytes())==counts
        summary={'initial_reader_model_minima':{p:{m:v['front_support']['0']['minimum_'+m] for m in ['robust','ordinary']} for p,v in fit['priors'].items()},
                 'chronological_source_replay':counts,'original_pixels_checked':bool(arg.native_directory)}
        print(json.dumps(summary,sort_keys=True,indent=2))
if __name__=='__main__':main()
