"""Time fresh single-thread workers and retain every guard or unresolved optimization."""
import datetime,hashlib,json,os,platform,subprocess,sys,time
from pathlib import Path
import scipy,numpy
from model import ROOT,CONFIG,quantities

def run():
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'); rows=[]; envinfo=dict(cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),None),python=sys.version.split()[0],numpy=numpy.__version__,scipy=scipy.__version__,started=datetime.datetime.now(datetime.timezone.utc).isoformat(),platform=platform.platform(),protocol_sha256=hashlib.sha256((ROOT/'PROTOCOL.md').read_bytes()).hexdigest())
    def save():
        p=ROOT/'results.tmp';p.write_text(json.dumps(dict(environment=envinfo,rows=rows),indent=2,sort_keys=True)+'\n');p.replace(ROOT/'results.json')
    for i,mode in [(0,'native')]+[(i,m) for i in range(1,len(CONFIG)+1) for m in ['structured','full_dp','normal','milp']]:
        z=dict(id=i,method=mode); rows.append(z)
        if i:
            n,nn=quantities(i);z['config']=CONFIG[i-1]; z['policies_per_root']=str(n);z['nodes']=nn
            if (mode=='normal' and (n>512 or n*n>100000)) or (mode=='milp' and nn>400):z['status']='predeclared_size_guard';save();continue
        t=time.monotonic();proc=subprocess.Popen([sys.executable,str(ROOT/'worker.py'),str(i),mode],stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env);peak=0;stat=Path('/proc')/str(proc.pid)/'status';why=None
        while proc.poll() is None:
            try:peak=max(peak,next((int(x.split()[1])/1024 for x in stat.read_text().splitlines() if x.startswith('VmRSS:')),0))
            except (FileNotFoundError,ProcessLookupError):pass
            if peak>3840 or time.monotonic()-t>35:
                why='RSS_limit' if peak>3840 else 'wall_limit';proc.kill();break
            time.sleep(.015)
        stdout,stderr=proc.communicate();z.update(wall_with_startup=time.monotonic()-t,sampled_peak_mib=peak)
        if why:z['status']=why
        elif proc.returncode:z.update(status='error',error=stderr.decode()[-2500:]);print(stderr.decode()[-1200:],flush=True)
        else:z.update(status='ran',output=json.loads(stdout))
        save();print(i,mode,z['status'],round(z['wall_with_startup'],3),flush=True)

if __name__=='__main__':run()
