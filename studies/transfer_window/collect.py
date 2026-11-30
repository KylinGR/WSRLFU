from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import json,argparse,hashlib
import numpy as np
from apparatus import HERE,Window,layout
from logic import decision,certificate
from trial_lock import verify
N={'fit':24,'test':80}
def boot(split):
    global s,model
    verify(split);s=Window()
    model=json.loads((HERE/'bank.json').read_text()) if split=='test' else None
def one(args):
    split,i=args
    names=('pass','wait','descend') if split=='fit' else ('pass','wait','descend','late','certificate','bayes')
    for schedule in (0,1):
        for cargo in (0,1):
            for name in names:
                folder=HERE/(split+'_raw')/f'{i:03d}'/f's{schedule}c{cargo}'/name
                if (folder/'episode.json').is_file() and (folder/'motion.npz').is_file():continue
                c=layout(split,i,cargo,schedule)
                chooser=certificate if name=='certificate' else (lambda f,l:decision(model,f,l)) if name=='bayes' else (lambda f,l:name)
                r,tr=s.run(c,chooser,folder);r['policy']=name
                folder.mkdir(exist_ok=True,parents=True)
                np.savez_compressed(folder/'motion.npz',track=tr)
                tmp=folder/'episode.tmp';tmp.write_text(json.dumps(r,separators=(',',':'))+'\n');tmp.replace(folder/'episode.json')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=N);p.add_argument('--workers',type=int,default=16);a=p.parse_args();verify(a.split)
    with ProcessPoolExecutor(a.workers,initializer=boot,initargs=(a.split,)) as ex:
        jobs=[ex.submit(one,(a.split,i)) for i in range(N[a.split])]
        for k,f in enumerate(as_completed(jobs),1):f.result();print(k,'/',len(jobs),flush=True)
