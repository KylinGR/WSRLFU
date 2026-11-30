"""Record source content integrity without bundling native sensor data."""
import argparse,collections,gzip,hashlib,json
from pathlib import Path
import source
def main(cache):
    contexts={};total=0;counts=collections.Counter()
    for f in sorted((cache/'indices').glob('*.json')):
        meta=json.loads(f.read_text());seq=meta['seq'];bypos={c['pos']:c for c in meta['chunks']};rows=[]
        for path in sorted((cache/'chunks'/seq).glob('*.json.gz'),key=lambda p:int(p.name.split('.')[0])):
            data=json.loads(gzip.decompress(path.read_bytes()));c=bypos[data['pos']]
            rows.append([data['pos'],c['size'],data['compressed_sha256'],[s['payload_sha256'] for s in data['laser']]])
            total+=c['size']
            for s in data['laser']:counts[str((len(s['r']),round(s['a'],5),round(s['amax'],5)))]+=1
        contexts[seq]=dict(tar=meta['tar'],bag_start_byte=meta['data'],bag_size=meta['size'],native_laser_message_count=sum(x['laser'] for x in meta['chunks']),footer_sha256=meta['footer_sha256'],chunks=rows)
    source.write(Path(__file__).with_name('native_manifest.json'),dict(revision=source.REV,pose_zip_sha256=hashlib.sha256((cache/'truth.zip').read_bytes()).hexdigest(),downloaded_chunk_bytes=total,scan_angular_shapes=dict(counts),meta=contexts))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);main(p.parse_args().cache)
