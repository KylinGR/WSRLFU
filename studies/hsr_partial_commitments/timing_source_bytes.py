"""Bind the measured policy grants to compressed and uncompressed native PCD bytes."""
import gzip
import json
from pathlib import Path
import sys
from zipfile import ZipFile

def count(trace,archive):
    runs=json.loads(gzip.decompress(trace.read_bytes()))
    output={}
    with ZipFile(archive) as original:
        for mode in ('partial','atomic'):
            tag='0.8/2/'+mode
            counts=dict(grants=0,input_uncompressed_pcd_bytes=0,source_zip_compressed_bytes=0)
            for key,ep in runs.items():
                if not key.startswith(tag+'/'):continue
                for day in ep['dates']:
                    for p in day['opens']:
                        member=f"{ep['room']}/scene{day['date']}/planes/{p}/merged_plane_clouds_ds002.pcd"
                        file=original.getinfo(member)
                        counts['input_uncompressed_pcd_bytes']+=file.file_size
                        counts['source_zip_compressed_bytes']+=file.compress_size
                        counts['grants']+=1
            output[tag]=counts
    return output

if __name__=='__main__':
    trace,archive,out=map(Path,sys.argv[1:])
    out.write_text(json.dumps(count(trace,archive),indent=2,sort_keys=True)+'\n')
