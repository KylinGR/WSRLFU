"""Independent native mask decoding and proof-witness verification, after the action replay."""
import argparse,gzip,hashlib,io,itertools,json,re
from pathlib import Path
from collections import Counter
import numpy as np
from masks import ALIASES
ROOT=Path(__file__).resolve().parent
REQ={'persist':(1,1),'appear':(-1,1),'disappear':(1,-1)}
def outcomes(a,b,req):
    if (a!=0 and a!=req[0]) or (b!=0 and b!=req[1]):return -1
    return 1 if (a,b)==req else 0
def main(tar,index):
    table=json.loads(index.read_text());log=json.loads(gzip.decompress((ROOT/'decisions.json.gz').read_bytes()));verified={};counts=Counter();evidence=Counter()
    with tar.open('rb') as f:
        for panel,rows in log['panels'].items():
            for r in rows:
                target=r['target'];s=[]
                for slot,(key,i) in enumerate(r['sources']):
                    address=(key,i)
                    if address not in verified:
                        ofs=table[key]['packets'][i]['offsets'];by={}
                        for kind in ('labels','intensity'):
                            n,size=ofs[kind];f.seek(n);buf=f.read(size)
                            assert hashlib.sha256(buf).hexdigest()==log['digests'][f'{key}/{i}/{kind}'];by[kind]=buf
                        content=io.BytesIO(by['labels']);line=content.readline()
                        while line.startswith(b'#') or not line.strip():line=content.readline()
                        n=int(line);names={}
                        for _ in range(n):
                            k,name=content.readline().split(None,1);names[int(k)]=re.sub(r'_\d+$','',name.decode().strip().lower())
                        a=np.loadtxt(content,dtype=np.int64).T[::-1,:]
                        if a.shape[1]==244:a=a[:,2:242]
                        assert a.shape==(320,240)
                        covered=np.sum(a!=0)/a.size
                        decoded={}
                        for name,aliases in ALIASES.items():
                            masses=[];det=0
                            for k in names:
                                if names[k] not in aliases:continue
                                yy,xx=np.nonzero(np.bitwise_and(a,2**k))
                                masses.append(len(xx))
                                if len(xx)>=256 and (max(xx)-min(xx)>=11) and (max(yy)-min(yy)>=11):det+=1
                            mm=max(masses,default=0)
                            decoded[name]=([1 if det else -1 if mm==0 and covered>=cut else 0 for cut in (.75,.5,.9)],det,mm)
                        verified[address]=decoded;counts['native_frames']+=1
                    signs,n,bits=verified[address][target];e=r['reference'][slot]
                    assert [e['state'],e['loose'],e['tight']]==signs and e['qualifying_instances']==n and e['max_pixels']==bits
                    s.append(signs[0]);counts['dated_target_receipts']+=1
                for event,(out,reads,rgb) in r['events'].items():
                    c,cost,method=event.split('/');req=REQ[c];counts['checked_policy_events']+=1
                    if method in ['copy_old','rgb_only']:continue
                    visible={i:s[i] for i in reads}
                    possible={outcomes(u,v,req) for u in (-1,0,1) for v in (-1,0,1) if all(z==(u,v)[i] for i,z in visible.items())}
                    assert possible=={out} and len(reads)==len(set(reads)) and 1<=len(reads)<=2
                    assert out==outcomes(*s,req)
                    if len(reads)==1:
                        assert out==-1 and s[reads[0]]==-req[reads[0]]
                        counts['single_read_certificates']+=1
                    counts['all_completion_certificate_checks']+=1
                if s[0]*s[1]==-1:evidence[panel+'/'+target+'/'+str(tuple(s))]+=1
    out=dict(counts=dict(counts),reversed_reference_signs=dict(evidence),decision_sha256=hashlib.sha256((ROOT/'decisions.json.gz').read_bytes()).hexdigest(),passed=True)
    (ROOT/'verification.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tar',type=Path);p.add_argument('index',type=Path);a=p.parse_args();main(a.tar,a.index)
