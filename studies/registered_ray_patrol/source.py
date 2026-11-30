"""Read author-released OpenLORIS raw ROS 1 laser chunks by byte range using their native indexes."""
from pathlib import Path
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
import argparse,bz2,hashlib,json,os,struct,subprocess,tarfile,time
ROOT=Path(__file__).resolve().parent
REV='cbc03108723d08322b23d0338680bffa9404cce9'
URL=f'https://huggingface.co/datasets/shixuesong/openloris-scene/resolve/{REV}/rosbag/'
TARS=('office1-1_7-rosbag.tar','corridor1-1_2-rosbag.tar','corridor1-3_5-rosbag.tar','home1-1_5-rosbag.tar','cafe1-1_2-rosbag.tar')
def get(file,start,n):
    for i in range(10):
        p=subprocess.run(['curl','-q','-fsSL','--connect-timeout','12','--max-time','60','-r',f'{start}-{start+n-1}',URL+file],capture_output=True)
        if p.returncode==0 and len(p.stdout)==n:return p.stdout
        time.sleep(min(3,i*.4))
    raise IOError((file,start,n,p.returncode,len(p.stdout),p.stderr[:140]))
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(v,separators=(',',':'))+'\n');tmp.replace(p)
def tar_index(name):
    rows=[];off=0
    for _ in range(28):
        blk=get(name,off,512)
        if blk[:512]==bytes(512):break
        size=tarfile.nti(blk[124:136]);member=blk[:100].split(b'\0',1)[0].decode()
        if member.endswith('.bag'):rows.append(dict(seq=Path(member).stem,tar=name,data=off+512,size=size))
        off+=512+(size+511)//512*512
    return rows
def fields(b):
    v={};i=0
    while i<len(b):
        ln=struct.unpack_from('<I',b,i)[0];i+=4;k,x=b[i:i+ln].split(b'=',1);i+=ln;v[k.decode()]=x
    return v
def record(s):
    z=s.read(4)
    if len(z)!=4:raise EOFError
    length=struct.unpack('<I',z)[0];h=fields(s.read(length));n=struct.unpack('<I',s.read(4))[0];return h,n
def num(b):return int.from_bytes(b,'little')
def ros_time(b):
    s,n=struct.unpack('<II',b);return s+n/1e9
def footer(seq):
    head=BytesIO(get(seq['tar'],seq['data'],4200));assert head.readline()==b'#ROSBAG V2.0\n';bh,_=record(head);start=num(bh['index_pos'])
    buffer=get(seq['tar'],seq['data']+start,seq['size']-start);s=BytesIO(buffer);channels={};chunks=[]
    while s.tell()<len(buffer):
        h,n=record(s);b=s.read(n);op=num(h['op'])
        if op==7:channels[num(h['conn'])]={'name':h['topic'].decode(),'type':fields(b)['type'].decode()}
        elif op==6:chunks.append({'pos':num(h['chunk_pos']),'a':ros_time(h['start_time']),'b':ros_time(h['end_time']),'counts':dict(struct.iter_unpack('<II',b))})
    chunks.sort(key=lambda x:x['pos'])
    for i,c in enumerate(chunks):
        c['size']=(chunks[i+1]['pos'] if i+1<len(chunks) else start)-c['pos']
        c['laser']=sum(v for conn,v in c['counts'].items() if channels[conn]['name']=='/scan')
        c['static']=sum(v for conn,v in c['counts'].items() if channels[conn]['name']=='/tf_static')
        del c['counts']
    return {**seq,'footer_sha256':hashlib.sha256(buffer).hexdigest(),'channels':channels,'chunks':chunks}
def inventory(folder):
    def one_tar(t):return tar_index(t)
    with ThreadPoolExecutor(max_workers=8) as pool:seqs=[v for group in pool.map(one_tar,TARS) for v in group]
    with ThreadPoolExecutor(max_workers=12) as pool:
        for v in pool.map(footer,seqs):write(folder/(v['seq']+'.json'),v);print('indexed',v['seq'],sum(c['laser'] for c in v['chunks']),flush=True)
def msg_header(body):
    seq,s,ns,n=struct.unpack_from('<IIII',body);return seq,s+ns/1e9,body[16:16+n].decode(),16+n
def laser(body):
    _,stamp,frame,i=msg_header(body);a,amax,da,tstep,tscan,rmin,rmax,n=struct.unpack_from('<7fI',body,i)
    rng=struct.unpack_from('<'+'f'*n,body,i+32)
    return dict(time=stamp,frame=frame,a=a,amax=amax,da=da,tstep=tstep,scan_time=tscan,rmin=rmin,rmax=rmax,r=[x if rmin<=x<=rmax else None for x in rng],payload_sha256=hashlib.sha256(body).hexdigest())
def tf(body):
    n=struct.unpack_from('<I',body)[0];i=4;out=[]
    for _ in range(n):
        _,stamp,parent,j=msg_header(body[i:]);i+=j;nchild=struct.unpack_from('<I',body,i)[0];i+=4;child=body[i:i+nchild].decode();i+=nchild;vals=struct.unpack_from('<7d',body,i);i+=56;out.append([parent,child,list(vals),stamp])
    return out
def read_chunk(meta,c):
    raw=get(meta['tar'],meta['data']+c['pos'],c['size']);s=BytesIO(raw);h,ln=record(s);compressed=s.read(ln)
    if h['compression']==b'bz2':data=bz2.decompress(compressed)
    elif h['compression']==b'none':data=compressed
    else:raise ValueError(h['compression'])
    assert len(data)==num(h['size'])
    s=BytesIO(data);scans=[];trans=[];ground=[]
    while s.tell()<len(data):
        z,n=record(s);b=s.read(n)
        if num(z['op'])!=2:continue
        name=meta['channels'][str(num(z['conn']))]['name']
        if name=='/scan':scans.append(laser(b))
        elif name=='/tf_static':trans.extend(tf(b))
        elif name=='/gt':
            ground.extend(tf(b))
    return dict(pos=c['pos'],compressed_sha256=hashlib.sha256(compressed).hexdigest(),laser=scans,transforms=trans,gt=ground)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();inventory(a.folder)
