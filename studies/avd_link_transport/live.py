"""Run the actual visual action policy using only archived features returned over a TCP socket."""
import argparse
from collections import Counter,defaultdict
import gzip,hashlib,json,multiprocessing,os,socket,struct,sys,time,zlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'avd_faiss_comparison'))
from compare import load_data
from model import OpticModel,one
from optics import codec,Vectors

u32=struct.Struct('!I')
def send(sock,data):sock.sendall(u32.pack(len(data))+data)
def receive(stream):
    prefix=stream.read(4)
    if not prefix:return None
    n,=u32.unpack(prefix);data=stream.read(n)
    if len(data)!=n:raise ConnectionError('truncated frame')
    return data

def serve(pipe,folder,src,mbps,rtt,cpu):
    os.sched_setaffinity(0,{cpu})
    assert os.sched_getaffinity(0)=={cpu}
    archive={}
    for name in ('full0-cold','scalar8-cold'):
        for row in json.loads(gzip.decompress((folder/(name+'.json.gz')).read_bytes())):
            for call in row['reads']:
                for r in call['records']:
                    k=(call['kind'],src[r['source_id']]);raw=(folder/'blobs'/r['sha256']).read_bytes()
                    assert len(raw)==r['bytes'] and hashlib.sha256(raw).hexdigest()==r['sha256']
                    archive[k]=raw
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0));listener.listen(1);pipe.send((listener.getsockname()[1],sorted(os.sched_getaffinity(0))));pipe.close()
        conn,_=listener.accept()
        with conn,conn.makefile('rb') as inp:
            conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            while (msg:=receive(inp)) is not None:
                typ='full' if msg[0]==1 else 'header'
                keys=np.frombuffer(msg[1:],dtype='>u2')
                blobs=[archive[(typ,int(i))] for i in keys]
                data=b''.join(u32.pack(len(b))+b for b in blobs)
                frame=u32.pack(len(data))+data
                start=time.monotonic()+rtt/1e3
                if not mbps:
                    conn.sendall(frame);continue
                for i in range(0,len(frame),8192):
                    chunk=frame[i:i+8192]
                    wait=start+(i+len(chunk))*8/(mbps*1e6)-time.monotonic()
                    if wait>0:time.sleep(wait)
                    conn.sendall(chunk)

class Link:
    def __init__(self,sock,src,keys,loader):
        self.sock=sock;self.inp=sock.makefile('rb');self.src=src;self.keys=keys
        self.load=loader;self.param=8;self.family='scalar';self.count=Counter();self.clear()
    def clear(self):
        self.orig={};self.headers={};self.data={}
    def request(self,ids,kind):
        dest=self.orig if kind=='full' else self.headers
        missing=[k for k in ids if k not in dest]
        if not missing:return
        msg=bytes([int(kind=='full')])+np.asarray([self.src[k] for k in missing],dtype='>u2').tobytes()
        send(self.sock,msg);response=receive(self.inp);assert response is not None
        self.count['requests']+=1;self.count['application_framed_received']+=len(response)+4
        self.count['application_framed_sent']+=len(msg)+4
        pos=0
        for k in missing:
            n,=u32.unpack_from(response,pos);pos+=4;b=response[pos:pos+n];pos+=n;self.count['payload_bytes']+=n
            assert b[:1] in (b'r',b'z')
            raw=zlib.decompress(b[1:]) if b[:1]==b'z' else b[1:]
            dest[k]=np.frombuffer(raw,dtype='<f4') if kind=='full' else codec.parse(raw,8)
        assert pos==len(response)
    def native(self,feat,obj,which):
        ids=[self.keys[obj][i] for i in which];self.request(ids,'full');x=self.load(feat)
        if len(ids)==len(self.keys[obj]):return np.clip(np.stack([self.orig[k] for k in ids])@x,-1,1)
        return np.array([np.clip(np.dot(self.orig[k],x),-1,1) for k in ids])
    def read(self,feat,obj,cert):
        assert cert
        ids=self.keys[obj]
        if obj not in self.data:
            self.request(ids,'header')
            parts=[np.stack([self.headers[k][j] for k in ids]) for j in range(5)]
            self.data[obj]=dict(zip(('q','l','u','N','R'),parts))
        return OpticModel.read(self,feat,obj,True)

def core_id(cpu):
    topology=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
    try:return (int((topology/'physical_package_id').read_text()),int((topology/'core_id').read_text()))
    except FileNotFoundError:return None

def choose_cpus(client,server):
    allowed=sorted(os.sched_getaffinity(0))
    if len(allowed)<2:raise ValueError('Two available CPUs are required for the TCP comparison.')
    client=allowed[min(10,len(allowed)-1)] if client is None else client
    if client not in allowed:raise ValueError('Requested client CPU is outside the process cpuset.')
    eligible=[i for i in allowed if i!=client]
    separate=[i for i in eligible if core_id(i)!=core_id(client)]
    if server is None:
        choices=separate or eligible
        server=next((i for i in choices if i>client),choices[0])
    if server not in eligible:raise ValueError('The server requires a different available CPU.')
    return client,server,allowed

def run(a):
    maincpu,servercpu,allowed=choose_cpus(a.client_cpu,a.server_cpu)
    os.sched_setaffinity(0,{maincpu})
    assert os.sched_getaffinity(0)=={maincpu}
    graph,jobs,cut=load_data(a.work);opts=(cut['f1'],cut['track'])
    gallery=json.loads((a.work/'gallery.json').read_bytes());keys={int(g):[k for _,k in rows] for g,rows in gallery.items()}
    src={k:i for i,k in enumerate(sorted({k for ks in keys.values() for k in ks}))}
    v=Vectors(a.work)
    obs={r[2] for s in graph.values() for f in s.values() for r in f['proposals'].values() if r and r[2]}
    current={k:v.get(k) for k in obs}
    ix=list(np.linspace(0,99,20,dtype=int))+list(400+np.linspace(0,99,20,dtype=int))
    base=json.loads(gzip.decompress((a.pq/'actions-full0.json.gz').read_bytes()))['f1/full/cold']
    rows=[];server_affinities={}
    context=multiprocessing.get_context('spawn')
    for name,speed,lat in [('loopback',0,0),('8M_8ms',8,8),('100M_8ms',100,8),('100M_50ms',100,50)]:
        recv,trans=context.Pipe(False)
        server=context.Process(target=serve,args=(trans,a.folder,src,speed,lat,servercpu));server.start();trans.close()
        if not recv.poll(45):raise TimeoutError('archive did not become ready')
        port,actual=recv.recv();recv.close()
        assert actual==[servercpu] and servercpu!=maincpu
        server_affinities[name]=actual
        with socket.create_connection(('127.0.0.1',port),timeout=45) as sock:
            sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);conn=Link(sock,src,keys,current.__getitem__)
            for cache in ('cold','shared'):
                for rep in range(3):
                    for mode in (('full','reopen') if rep%2==0 else ('reopen','full')):
                        assert os.sched_getaffinity(0)=={maincpu}
                        held=set();conn.count.clear();conn.clear();beg=time.perf_counter_ns();seen=0
                        for idx in ix:
                            if cache=='cold':held.clear();conn.clear()
                            trace,*_=one(conn,graph,jobs[idx][1],opts,mode,held,memo=None)
                            assert trace==base[idx];seen+=len(trace)
                        elapsed=time.perf_counter_ns()-beg
                        assert os.sched_getaffinity(0)=={maincpu}
                        rows.append(dict(profile=name,cache=cache,rep=rep,mode=mode,seconds=elapsed/1e9,views=seen,jobs=len(ix),**conn.count))
            sock.shutdown(socket.SHUT_WR);conn.inp.close()
        server.join(10);assert server.exitcode==0
        print(name,rows[-2:],flush=True)
    a.out.write_text(json.dumps(dict(runs=rows,catalog_indices=list(map(int,ix)),client_affinity=[maincpu],server_affinity_by_profile=server_affinities,original_available_cpus=allowed,client_physical_core=core_id(maincpu),server_physical_core=core_id(servercpu),independent_server_start_method=context.get_start_method()),sort_keys=True,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','pq','folder','out'):p.add_argument(k,type=Path)
    p.add_argument('--client-cpu',type=int);p.add_argument('--server-cpu',type=int)
    if sys.flags.optimize:p.error('Run with verification assertions enabled.')
    run(p.parse_args())
