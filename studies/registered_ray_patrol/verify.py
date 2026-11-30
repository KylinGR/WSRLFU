"""Independent subset of native ray visibility reconstructed with SciPy SLERP and explicit endpoints."""
import argparse, collections, gzip, itertools, json, zipfile,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

def main(cache):
    base=Path(__file__).resolve().parent
    rows=json.loads((base/'measurements.json').read_text());result=json.loads((base/'results.json').read_text())
    reg=json.loads((cache/'sampling.json').read_text());z=zipfile.ZipFile(cache/'truth.zip')
    def chunk(name,p):return json.loads(gzip.decompress((cache/'chunks'/name/(str(p)+'.json.gz')).read_bytes()))
    sources={};station_cache={};sha={}
    def frames(name,idx):
        if (name,idx) in station_cache:return station_cache[name,idx]
        if name not in sources:
            poses=np.loadtxt(z.open('per-sequence/'+name+'/groundtruth.txt'))
            poses=np.unique(poses,axis=0);stamps,counts=np.unique(poses[:,0],return_counts=True);poses=poses[np.isin(poses[:,0],stamps[counts==1])];assert np.all(np.diff(poses[:,0])>0)
            gt=Slerp(poses[:,0],Rotation.from_quat(poses[:,4:]));tf=chunk(name,reg[name]['static'])['transforms']
            ext=np.array(next(x[2] for x in tf if x[:2]==['base_link','laser']));sources[name]=(poses,gt,ext)
        poses,gt,ext=sources[name];ids=reg[name]['stations'][idx];t=reg[name]['grid'][idx];allr=[]
        for i,pos in enumerate(ids):
            native=chunk(name,pos)['laser'];s=min(native,key=lambda n:abs(n['time']-(t+[-.09,0,.09][i])))
            if abs(s['time']-(t+[-.09,0,.09][i]))>.06:return None
            rr=np.array(s['r'],float);time=s['time']+np.arange(len(rr))*s['tstep'];k=np.searchsorted(poses[:,0],time)
            if any(k==0) or any(k==len(poses)) or any(poses[k,0]-poses[k-1,0]>.35):return None
            R=gt(time);p=np.column_stack([np.interp(time,poses[:,0],poses[:,j]) for j in (1,2,3)])
            o=p+R.apply(np.tile(ext[:3],(len(rr),1)));a=s['a']+s['da']*np.arange(len(rr));u=np.c_[np.cos(a),np.sin(a),np.zeros(len(a))]
            d=R.apply(Rotation.from_quat(ext[3:]).apply(u));end=o+rr[:,None]*d
            allr.append((s['time'],s['payload_sha256'],o,d,end,rr,a))
        if len({r[1] for r in allr})!=3:return None
        station_cache[name,idx]=allr;sha[name,idx]=set(r[1] for r in allr);return allr
    def adjudicate(q,scans,margin):
        v=[]
        for _,_,o,d,end,rr,_ in scans:
            hits=np.linalg.norm(end-q,axis=1)<=margin[0];vec=q-o
            t=np.einsum('ij,ij->i',vec,d);cross=np.linalg.norm(np.cross(vec,d),axis=1)
            passing=(cross<=margin[1])&(t>0)&(rr>=t+.3)
            v.append(int(np.sum(hits)>=3)-int(np.sum(passing)>=3))
        return int(v.count(1)>=2 and -1 not in v)-int(v.count(-1)>=2 and 1 not in v)
    count=0;audits=0;visits=collections.Counter()
    for name in sorted({r['visit'] for r in rows}):
        eligible=[r for r in rows if r['visit']==name and r['menu']]
        take=eligible[::max(1,len(eligible)//5)][:6]
        old=name.split('-')[0]+'-1'
        for r in take:
            raw=frames(old,r['seed'])[1];i=np.argmin(abs(raw[-1]-np.deg2rad(r['bearing'])))
            f=.65 if r['stratum']=='through' else 1.;q=raw[2][i]+(raw[4][i]-raw[2][i])*f
            for m,margin in enumerate([(.13,.08),(.10,.06),(.16,.10)]):
                for a in r['menu']:
                    for nn,index,expected in [(name,a['station'],a['paid'][m]),(old,a['archive'],a['prior'][m])]:
                        assert adjudicate(q,frames(nn,index),margin)==expected;count+=1
                for nn,g in [(old,r['old'][m]),(name,r['current'][m])]:
                    votes=[]
                    for h in range(1,len(reg[nn]['grid']),2):
                        fr=frames(nn,h)
                        if fr is None:continue
                        if nn==name and not (frames(nn,r['menu'][0]['station'])[1][0]-8<=fr[1][0]<=frames(nn,r['menu'][1]['station'])[1][0]+8):continue
                        v=adjudicate(q,fr,margin)
                        if v:votes.append((v,fr[1][2][np.argmin(abs(fr[1][-1]))][:2]))
                    vals={x for x,_ in votes};expected=0
                    if len(vals)==1 and any(np.linalg.norm(u[1]-v[1])>=.25 for u,v in itertools.combinations(votes,2)):expected=votes[0][0]
                    assert g==expected;audits+=1
            visits[name]+=1
    for name in reg:
        even=set().union(*(v for (n,i),v in sha.items() if n==name and i%2==0));odd=set().union(*(v for (n,i),v in sha.items() if n==name and i%2));assert not even&odd
    out=dict(selected_queries=dict(visits),native_local_receipt_checks=count,native_independent_multistation_reference_checks=audits,even_odd_overlap=0,measurement_sha256=hashlib.sha256((base/'measurements.json').read_bytes()).hexdigest())
    (base/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);main(p.parse_args().cache)
