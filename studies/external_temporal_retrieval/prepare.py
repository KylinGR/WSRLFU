"""Extract publisher members (CRC checked) from either a local or a byte-range STARBench archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile
import zlib

URL = "https://utexas.box.com/shared/static/huy3ljgd1legpnjdvgtnvsl77fifyp2e.zip"
TASKS = "https://utexas.box.com/shared/static/o5lg2ysjk7n4rggj5rpzzzkezk54tho5.zip"
SOURCE = "7a4c5a97f33e2c1f8d07c5265aa93dd7e342ebe6"
TASKS_SHA256 = "2ddfec263cbe7fce8c1fbe80bd708ac45e1fab3af5f09215615c80b07fd07fbf"


def orders(tasks):
    if sha256(tasks.read_bytes()).hexdigest() != TASKS_SHA256:
        raise ValueError("The task archive differs from the registered STARBench release")
    with ZipFile(tasks) as z:
        rows=csv.DictReader(io.StringIO(z.read("starbench_tasks/tasks_summary.csv").decode()))
        result={}
        for row in rows:
            if (row["task_family"],row["task_type"])!=("visible","spatial_temporal"):
                continue
            uid=row["task_uid"]
            task=json.loads(z.read(f"starbench_tasks/spatial_temporal/{uid}.json"))
            assert len(task["tasks"])==1
            assert task["tasks"][0]["instance_name"]==row["obj_uid"]
            result[uid]=task
        assert len(result)==45
    return result


def range_request(start,end):
    with urlopen(Request(URL,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}),timeout=180) as r:
        assert r.status==206 and r.headers["Content-Range"].startswith(f"bytes {start}-{end}/")
        return r.read()


def public_directory(work):
    p=work/"central-sparse.zip"
    if not p.exists():
        # ZIP64 central directory of the pinned public archive. Fetch only its directory.
        size=35232513311; start=35191190801
        data=range_request(start,size-1)
        fd, tmp=tempfile.mkstemp(dir=work)
        with os.fdopen(fd,"wb") as out:
            out.seek(start);out.write(data)
        os.replace(tmp,p)
    return p


class Source:
    def __init__(self,root,zip_path,remote):
        self.root=root
        self.zip_path=zip_path
        self.remote=remote
        with ZipFile(zip_path) as z:
            self.members={f.filename:f for f in z.infolist()}
        assert len(self.members)==280817

        self.lock=threading.Lock()
        self.endpoint=None
        self.client=None
        if remote:
            try:
                import httpx
                self.client=httpx.Client(limits=httpx.Limits(max_connections=16,max_keepalive_connections=16),
                                         timeout=httpx.Timeout(90,connect=20),follow_redirects=True)
            except ImportError:
                pass

    def source_bytes(self,start,end):
        if self.client is None:return range_request(start,end)
        with self.lock:
            if self.endpoint is None:
                # Resolve the public source once; keep the temporary signed redirect solely in memory.
                response=self.client.get(URL,headers={"Range":"bytes=0-99"})
                if response.status_code!=206:raise RuntimeError("Failed to resolve source byte ranges")
                self.endpoint=response.url
            endpoint=self.endpoint
        r=self.client.get(endpoint,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"})
        if r.status_code in (401,403):
            with self.lock:
                if self.endpoint==endpoint:self.endpoint=None
            raise RuntimeError("Source download redirect expired")
        if r.status_code!=206 or not r.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"):
            raise RuntimeError(f"Source did not honor range, HTTP {r.status_code}")
        return r.content

    def get(self,name):
        out=self.root/name
        f=self.members[name]
        if out.is_file() and out.stat().st_size==f.file_size:
            content=out.read_bytes()
            if zlib.crc32(content)&0xffffffff==f.CRC:
                return out
            raise ValueError(f"Corrupt pre-existing source: {name}")
        if self.remote:
            a=f.header_offset; length=f.compress_size
            b=min(self.zip_path.stat().st_size-1,a+length+1023)
            for i in range(6):
                try:
                    blob=self.source_bytes(a,b)
                    assert blob[:4]==b"PK\x03\x04"
                    n,e=struct.unpack_from("<HH",blob,26)
                    assert blob[30:30+n].decode()==name
                    compressed=blob[30+n+e:30+n+e+length]
                    content=zlib.decompress(compressed,-15) if f.compress_type==8 else compressed
                    break
                except Exception as exc:
                    if i==5:raise RuntimeError(f"Could not retrieve verified ZIP member {name}: {type(exc).__name__}") from None
                    time.sleep(1+i)
        else:
            with ZipFile(self.zip_path) as z:content=z.read(name)
        assert len(content)==f.file_size and zlib.crc32(content)&0xffffffff==f.CRC
        out.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(dir=out.parent)
        with os.fdopen(fd,"wb") as dest:dest.write(content)
        os.replace(tmp,out)
        return out


def pose_member(bag):
    # The symbolic actor uses only pose/frame fields; the caption actor also uses base_caption.
    return "caption_gpt4o_nframe1.json" if bag=="scene15_d4248decbacda9ea" else "caption_molmo_nframe1.json"


def members(bags):
    return [f"starbench_data/{b}/0/{name}" for b in sorted(bags) for name in (
                "graph.json","gt_annotations.json",pose_member(b),"instance_colors.json")]


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path);cli.add_argument("--archive",type=Path)
    cli.add_argument("--workers",type=int,default=8)
    a=cli.parse_args()
    a.work.mkdir(parents=True,exist_ok=True)
    tasks=a.work/"tasks.zip"
    if not tasks.exists():
        with urlopen(TASKS,timeout=65) as r:tasks.write_bytes(r.read())
    dataset=orders(tasks);bags={bag for t in dataset.values() for bag in t["bagnames"]}
    source=Source(a.work/"extracted",a.archive or public_directory(a.work),not a.archive)
    with ThreadPoolExecutor(a.workers) as pool:
        for i,_ in enumerate(pool.map(source.get,members(bags)),1):
            if i%16==0:print(i,"/",4*len(bags),flush=True)
    print("source commit",SOURCE,"task archive SHA256",sha256(tasks.read_bytes()).hexdigest())
