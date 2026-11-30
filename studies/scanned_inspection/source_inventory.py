"""Read each original Replica release file or its contiguous downloaded slices and verify the gzip stream."""
import argparse,hashlib,json,subprocess,time
from pathlib import Path
def run(registry,folder,output,ranges,wait_for_ranges=False):
    descriptions=json.loads(registry.read_bytes())
    if isinstance(descriptions,dict):descriptions=descriptions['official_release_parts']
    all_parts=[]
    gzip=subprocess.Popen(['gzip','-t'],stdin=subprocess.PIPE)
    try:
        for row in descriptions:
            name=row['file'];size=row['size'] if 'size' in row else row['bytes'];sha=hashlib.sha256();n=0
            pieces=[folder/(name+f'-{start:010d}') for start in range(0,size,48000000)] if ranges else [folder/name]
            for part in pieces:
                if wait_for_ranges:
                    deadline=time.monotonic()+7200
                    while not part.exists():
                        if time.monotonic()>deadline:raise TimeoutError(part)
                        time.sleep(2)
                with part.open('rb') as source:
                    while chunk:=source.read(2**20):
                        sha.update(chunk);n+=len(chunk);gzip.stdin.write(chunk)
            assert n==size
            if row.get('sha256'):assert sha.hexdigest()==row['sha256']
            all_parts.append({'file':name,'bytes':n,'sha256':sha.hexdigest()})
        gzip.stdin.close();assert gzip.wait()==0
    finally:
        if gzip.poll() is None:gzip.kill()
    output.write_text(json.dumps({'source':'https://github.com/facebookresearch/Replica-Dataset/releases/tag/v1.0','total_bytes':sum(x['bytes'] for x in all_parts),'official_release_parts':all_parts,'concatenated_gzip_crc_and_length_verified':True},indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('registry',type=Path);p.add_argument('folder',type=Path);p.add_argument('out',type=Path);p.add_argument('--ranges',action='store_true');a=p.parse_args();run(a.registry,a.folder,a.out,a.ranges)
