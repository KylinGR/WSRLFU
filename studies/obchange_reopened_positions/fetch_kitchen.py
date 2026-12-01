"""Fetch exactly two authorized public ROS bag members of Kitchen.zip, checking CRC and size."""
import argparse
import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path
from urllib.request import Request,urlopen
from zipfile import ZipFile

URL="https://researchdata.tuwien.ac.at/api/records/y3ggy-hxp10/files/Kitchen.zip/content"
SIZE=6539151424
def segment(start,end):
    url=f"{URL}?range={start}-{end}"
    request=Request(url,headers={"Range":f"bytes={start}-{end}"})
    response=urlopen(request,timeout=180)
    if response.status!=206 or response.headers["Content-Range"]!=f"bytes {start}-{end}/{SIZE}":
        response.close();raise IOError(f"Incorrect HTTP byte range {start} through {end}")
    return response
def fetch(folder):
    folder.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile() as tail:
        n=262144;tail.seek(SIZE-n)
        with segment(SIZE-n,SIZE-1) as response:tail.write(response.read())
        tail.flush()
        with ZipFile(tail.name) as z:
            for name in ("scene2.bag","scene3.bag"):
                info=z.getinfo("GH30_kitchen/"+name)
                with segment(info.header_offset,info.header_offset+255) as response:prefix=response.read()
                h=struct.unpack("<4s5H3L2H",prefix[:30]);start=info.header_offset+30+h[-2]+h[-1]
                if info.compress_type!=8:raise ValueError("Expected ZIP DEFLATE member")
                de=zlib.decompressobj(-15);crc=0;total=0;part=folder/(name+".partial")
                with part.open("wb") as dest:
                    chunk=8*1024*1024
                    for rel in range(0,info.compress_size,chunk):
                        stop=min(rel+chunk,info.compress_size)-1
                        with segment(start+rel,start+stop) as response:compressed=response.read()
                        if len(compressed)!=stop-rel+1:raise IOError("Incomplete range")
                        raw=de.decompress(compressed);dest.write(raw);crc=zlib.crc32(raw,crc);total+=len(raw)
                    raw=de.flush();dest.write(raw);crc=zlib.crc32(raw,crc);total+=len(raw)
                if crc!=info.CRC or total!=info.file_size:raise IOError("Decoded bag size or publisher ZIP CRC disagrees")
                os.replace(part,folder/name);print(name,total,f"{crc:08x}",flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("folder",type=Path);fetch(ap.parse_args().folder)
