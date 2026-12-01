"""Use only a sealed policy table, current side symbol, explicitly acquired bits and terminal pixels."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from collections import Counter
import json,sys,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent;PREV=ROOT.parent/'priced_archive_patrol'

def registry():
    z=json.loads((ROOT/'frozen_policies.json').read_text())['late12/8'];sup=z['games']['*']['support'];weather,draw,cargo=[np.random.default_rng(k) for k in np.random.SeedSequence(630771).spawn(3)];ws=[]
    for i,g in product(range(3),range(2)):
        packs=cargo.permutation([0,1,0,1]);
        for j,h in enumerate(product((0,1),repeat=2)):
            now=[int(v^(weather.random()<d)) for v,d in zip(h,[.1,.4])]; m=int(draw.choice(len(sup),p=[s['p'] for s in sup]));ws.append(dict(i=i,g=g,c=int(packs[j]),h=list(h),now=now,id=sup[m]['id']))
    return ws

def boot():
    global robot,policies,nativeconf
    sys.path.insert(0,str(PREV));from live import LivePatrol,config
    nativeconf=config;robot=LivePatrol();policies=json.loads((ROOT/'frozen_policies.json').read_text())['late12/8']['policies']

def execute(job):
    i,g,c,h,now,pid=[job[k] for k in ['i','g','c','h','now','id']];path=ROOT/'native_live'/f'{i}_{g}_{h[0]}{h[1]}';path.mkdir(exist_ok=True,parents=True);f=path/'episode.json'
    if f.exists():return
    table=policies[pid]['actions'];robot.current_optics=tuple(now);robot.signed=None;terminal=[];hits=[]
    def choose(context,symbol,cache,nroot,nside):
        state=(None if context=='front' else symbol,0,nside*12,cache.get(0,-1),cache.get(1,-1));tag='/'.join('n' if x is None else str(x) for x in state);a,sign=table[tag];hits.append([tag,a]);
        if sign is not None:terminal[:]=[sign]
        return a
    def reader(y):return y if y>=0 and terminal[0][y] else -1
    robot.reader=reader;result=robot.execute(nativeconf('live',i,g,c),choose,h.__getitem__,(0,12),path,True);result.update(registry=job,signed=robot.signed,requested=hits);temp=path/'episode.tmp';temp.write_text(json.dumps(result,separators=(',',':'))+'\n');temp.replace(f)

def verify():
    from PIL import Image
    jobs=registry();original=0;seen={}
    for p in sorted((PREV/'native/live').glob('*/*/episode.json')):
        r=json.loads(p.read_text());i,g,c,h,n=r['world'];hist=tuple((e['stage'],e['a']) for e in r['events']);seen.setdefault((i,g,c,hist),[]).append(r)
    statuses=Counter();roots=Counter();rows=[];matches=0;opp=0;total=0;pixels=0;read_count=0
    for j in jobs:
        i,g,c,h,now=[j[k] for k in ['i','g','c','h','now']];pp=ROOT/'native_live'/f'{i}_{g}_{h[0]}{h[1]}';r=json.loads((pp/'episode.json').read_text());assert r['registry']==j; got=r['signed'];src=r['source'];q=next((o for o in r['receipt'] if src>=0 and o['open']==now[src] and o['cargo']==c),None)
        if q:
            assert got and q['y']==got['y'] and got['photo']==q['sha']==hashlib.sha256(np.asarray(Image.open(pp/'transmitted.png')).tobytes()).hexdigest();pixels+=1
        else:assert got is None
        y=got['label'] if got else -1;status='omitted' if y<0 or not r['served'] else 'correct' if y==c and q['eligible'] else 'wrong';statuses[status]+=1;old=set();ac=[]
        for event in r['events']:
            a=event['a'];ac.append(a)
            if a.startswith('read'):
                k=int(a[-1]);assert k not in old and event['value']==h[k];old.add(k);assert abs(event['elapsed'][1]-event['elapsed'][0]-(0 if event['stage']=='front' else 12))<1e-7
        assert [e[1] for e in r['requested']]==ac;roots[ac[0]]+=1;cost=r['elapsed']+8*len(old)+{'omitted':90,'correct':0,'wrong':180}[status];total+=cost;read_count+=len(old)
        hist=tuple((e['stage'],e['a']) for e in r['events']);ref=seen.get((i,g,c,hist),[])
        if ref:
            assert all((e['track'],e['carriage'],e['elapsed'])==(r['track'],r['carriage'],r['elapsed']) for e in ref);matches+=1
        rows.append(dict(i=i,g=g,history=h,chosen=j['id'],actions=ac,status=status,loss=cost))
    ans=dict(native_integrations=len(rows),layouts=3,rights='simulation executed with sealed mixture, .1/.4 lower/upper actual mismatch',roots=roots,terminal=statuses,actual_reads=read_count,mean_loss=total/len(rows),independent_native_trajectory_matches=matches,transmitted_pixel_hash_matches=pixels,rows=rows);(ROOT/'native_live_audit.json').write_text(json.dumps(ans,sort_keys=True,indent=2)+'\n');print({k:v for k,v in ans.items() if k!='rows'})
if __name__=='__main__':
    if sys.argv[1]=='registry':
        p=ROOT/'live_registry.json';p.write_text(json.dumps(registry(),indent=2)+'\n');print(hashlib.sha256(p.read_bytes()).hexdigest());
    elif sys.argv[1]=='verify':verify()
    else:
        jobs=json.loads((ROOT/'live_registry.json').read_text());assert jobs==registry()
        with ProcessPoolExecutor(int(sys.argv[1]),initializer=boot) as pool:list(pool.map(execute,jobs))
