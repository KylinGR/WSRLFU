"""Bounded, isolated comparisons with saved, independently verified incumbents."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import resource
from time import perf_counter
from solver import Task
from verify import verify

HERE=Path(__file__).resolve().parent
METHODS=("ihs","optux","bdd","delete","brute")
CTX=get_context("fork")
def key(p):return sha256(json.dumps(p,separators=(",",":"),sort_keys=True).encode()).hexdigest()

def job_child(conn,p,method):
    mem=int(next(l.split()[1] for l in Path("/proc/self/status").read_text().splitlines() if l.startswith("VmSize")))*1024
    resource.setrlimit(resource.RLIMIT_AS,(mem+1024**3,mem+1024**3))
    conn.send(("begin",None));last=[0.]
    try:
        task=Task(p);tag=task.status()
        if tag!="ready":
            conn.send(("done",dict(status=tag,proof=None,lower=0,worlds=[])));return
        base=dict(status="bounded",proof=task.ids,lower=0,worlds=[])
        conn.send(("partial",base))
        if method=="ihs":
            def snapshot(r):
                now=perf_counter()
                if now-last[0]>.08:
                    conn.send(("partial",r));last[0]=now
            record=task.ihs(snapshot)
        else:
            if method=="optux":ans=task.optux();aux={}
            elif method=="bdd":ans,n=task.bdd();aux=dict(enumerated_families=n)
            elif method=="delete":ans=task.delete();aux={}
            else:ans=task.brute();aux={}
            record=dict(status="minimal" if method=="delete" else "optimal",proof=ans,lower=0,worlds=[],**aux)
        conn.send(("done",record))
    except MemoryError:
        conn.send(("memory",None))
    except BaseException as exc:
        conn.send(("error",type(exc).__name__+": "+str(exc)))
    finally:conn.close()

def one(job):
    fingerprint,p,method=job
    recv,send=CTX.Pipe(duplex=False);child=CTX.Process(target=job_child,args=(send,p,method))
    child.start();send.close()
    if not recv.poll(20):child.kill();child.join();raise RuntimeError("worker could not initialize")
    assert recv.recv()[0]=="begin"
    t=perf_counter();record=dict(status="unresolved",proof=None,lower=0,worlds=[]);why="complete"
    while True:
        remaining=1.-(perf_counter()-t)
        if remaining<=0 or not recv.poll(remaining):why="wall_cap";break
        try:kind,payload=recv.recv()
        except EOFError:why="process_terminated";break
        if kind in ("partial","done"):record=payload
        if kind=="done":break
        if kind=="error":raise RuntimeError((fingerprint,method,payload))
        if kind=="memory":why="memory_cap";break
    duration=perf_counter()-t
    if child.is_alive() and why!="complete":child.kill()
    child.join();recv.close()
    start=perf_counter();validated=verify(p,record);verify_time=perf_counter()-start
    return dict(instance=fingerprint,method=method,reason=why,seconds=duration,check_seconds=verify_time,
                verified=validated,**record)
def setup(file):
    data=json.loads(file.read_bytes());mapping={};weighted=[]
    for c in data["cases"]:
        p=c["problem"];uid=key(p);mapping[uid]=p;weighted.append({k:v for k,v in c.items() if k!="problem"}|dict(instance=uid))
    return mapping,weighted
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("inputs",type=Path);a.add_argument("output",type=Path)
    a.add_argument("--workers",type=int,default=4);args=a.parse_args()
    assert 1<=args.workers<=6
    mapping,weighted=setup(args.inputs)
    tasks=[(uid,p,method) for uid,p in mapping.items() for method in METHODS
           if method!="brute" or p["n"]<=10 and len(p["receipts"])<=12]
    with args.output.open("x") as out,ProcessPoolExecutor(args.workers,mp_context=CTX) as pool:
        for row in pool.map(one,tasks,chunksize=1):
            out.write(json.dumps(row,separators=(",",":"))+"\n");out.flush()
    print("unique",len(mapping),"occurrences",len(weighted),"solver runs",len(tasks))
