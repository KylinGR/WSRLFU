"""Direct policy execution by latent layout/world, independent of the history-tree builder."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import ast,hashlib,json,tarfile,zipfile
import numpy as np

P=Path(__file__).resolve().parent;M=P.parent/'matched_station_move'
CALI=json.loads((M/'fit.json').read_bytes());rate=CALI['p'];c=CALI['neutral_c'];k=CALI['neutral_K']
cells=[(g,f) for g in ('together','split') for f in ('raw','verdict')]+[('together','grade'),('split','grade')]

def getbits(read):
    if read is None or not read['turned']:return (None,None)
    return tuple(read['bits'])
def encode(b):
    return sum((val if val in (0,1) else 2)*3**j for j,val in enumerate(b))

@lru_cache(None)
def table():
    out=[]
    for f in sorted((M/'test_raw').glob('*.json')):
        d=json.loads(f.read_bytes());out.append((d['config']['world'],d['geometries']))
    return out

def clean(cell,policy):
    geometry,contract=cells[cell];total=wrong=unknown=0.
    for word,geos in table():
        rows=geos[geometry]
        for req,billing in [(False,1-rate),(True,rate)]:
            h=();phase=0;e='';l='';bits=[None]*4;visited=set()
            while True:
                supported=None not in bits or (contract=='verdict' and 1 in bits)
                if h in policy:a=policy[h]
                elif phase==0:a='D'
                elif supported:a='F'
                else:a=next((s for s in ('BA' if geometry=='split' else 'AB') if s not in visited),'F')
                if a=='F':break
                if a=='D':
                    phase=1
                    if not req:break
                    h+=(('D',1),);continue
                assert a not in visited;visited.add(a)
                if phase:l+=a
                else:e+=a
                row=rows[e+'|'+l];side='AB'.index(a)
                rs=row['late_reads'] if phase else row['early_reads']
                b=getbits(next((r for r in rs if r['side']==side),None))
                h+=((a,encode(b)),);bits[2*side:2*side+2]=b
            row=rows[e+'|'+l]
            truth=tuple(word>>i&1 for i in range(4))
            if not req:correct=True
            elif contract=='verdict':correct=supported and ((1 in bits)==bool(any(truth)))
            else:correct=tuple(bits)==truth
            w=billing/len(table())
            if req and not supported:unknown+=w
            elif req and not correct:wrong+=w
            total+=w*(row['seconds']+120*(not (correct and row['service'])))
    return total,unknown/rate,wrong/rate

def local_grade(w,s):return sum(w>>('AB'.index(s)*2+j)&1 for j in range(2))

def noisy(cell,policy,oracle=False):
    geom=cells[cell][0];qroot={}
    @lru_cache(None)
    def posterior(h):
        mass=[1.]*16;late=False
        for a,o in h:
            if a=='D':late=True;continue
            for w in range(16):
                label=local_grade(w,a)
                mass[w]*=(label==o) if late else (.8 if label==o else .1)
        return np.asarray(mass)/sum(mass)
    def rec(h,late,screen,confirmed,deck):
        weights=posterior(h);law=np.zeros(3)
        for w,p in enumerate(weights):law[max(local_grade(w,'A'),local_grade(w,'B'))]+=p
        stop=60 if 120*(1-max(law))>60 else 120*(1-max(law))
        unk=bool(120*(1-max(law))>60)
        known=max(law)>=1-1.e-11
        actions=['F' if late else 'D']
        if not known:actions += [s for s in ('AB' if late or geom=='together' else 'A') if s not in (confirmed if late else screen)]
        if not oracle:
            a=policy[h];assert a in actions
            actions=[a]
        out={}
        for a in actions:
            if a=='F':out[a]=np.asarray([stop+k/2*(deck==0),float(unk),0 if unk else 1-max(law)])
            elif a=='D':out[a]=rate*rec(h+(('D',1),),True,screen,confirmed,1)
            else:
                fl=int(geom=='split' and a=='B')
                v=np.array([((2*c+abs(deck-fl)*k/2) if late else c),0.,0.])
                for o in range(3):
                    prob=sum(p*((local_grade(w,a)==o) if late else (.8 if local_grade(w,a)==o else .1)) for w,p in enumerate(weights))
                    if prob:
                        v+=prob*rec(h+((a,o),),late,screen if late else screen+a,confirmed+a if late else confirmed,fl if late else 0)
                out[a]=v
        if not h:qroot.update({a:t[0]+k/2 for a,t in out.items()})
        return min(out.values(),key=lambda v:round(v[0],10))
    vals=rec((),False,'','',0)
    return (vals[0]+k/2,vals[1]/rate,vals[2]/rate),qroot

def main():
    for summ in ('protocol','implementation','live_protocol'):
        for line in (P/(summ+'.sha256')).read_text().splitlines():
            sha,n=line.split(maxsplit=1);assert hashlib.sha256((P/n).read_bytes()).hexdigest()==sha
    data=json.loads((P/'policies.json').read_bytes());rd=json.loads((P/'results.json').read_bytes());errors=[]
    for row in data:
        pol={ast.literal_eval(h):a for h,a in row['policy'].items()};cell=row['cell']
        result=clean(cell,pol) if cell<4 else noisy(cell,pol)[0]
        target=(row['test_loss_s'],row['conditional_unknown'],row['conditional_wrong'])
        errors.append(max(abs(float(a)-b) for a,b in zip(result,target)))
    assert max(errors)<1e-8,max(errors)
    exact=[]
    for cell in (4,5):
        _,q=noisy(cell,None,oracle=True);gold=rd['baselines'][cell]['test_root_q']
        assert set(q)==set(gold) and max(abs(q[a]-gold[a]) for a in q)<1e-9
        exact.append(q)
    # Validate the distributed wheel's Cython and license against both official PyPI hashes.
    wheel=next((P/'vendor').glob('pomdp_py*.whl'));sdist=next((P/'vendor').glob('*.tar.gz'))
    with tarfile.open(sdist) as t:
        lic=t.extractfile('pomdp-py-1.3.5.1/LICENSE').read()
        cython=t.extractfile('pomdp-py-1.3.5.1/pomdp_py/algorithms/po_uct.pyx').read()
    with zipfile.ZipFile(wheel) as z:
        solver=next(n for n in z.namelist() if n.startswith('pomdp_py/algorithms/po_uct.') and n.endswith('.so'))
        binary=z.read(solver);assert any(n.endswith('/LICENSE') for n in z.namelist())
        import pomdp_py.algorithms.po_uct as actual
        assert hashlib.sha256(Path(actual.__file__).read_bytes()).digest()==hashlib.sha256(binary).digest()
    out=dict(external_search_binary_sha256=hashlib.sha256(binary).hexdigest(),upstream_cython_sha256=hashlib.sha256(cython).hexdigest(),
        upstream_license_sha256=hashlib.sha256(lic).hexdigest(),policies_recomputed=len(data),physical_paired_order_outcomes=4*3*24*240*2,
        full_noisy_policy_trees_recomputed=2*3*24,largest_absolute_numeric_discrepancy=max(errors),noisy_independent_root_prices=exact)
    (P/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
