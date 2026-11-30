"""Collect the author's paired, registered floor-2 laser segments and route indices."""
import argparse, concurrent.futures, csv, hashlib, io, json, os, re, shutil
from pathlib import Path
from urllib.request import Request,urlopen
from source_listing import items
P=Path(__file__).resolve().parent
CSV='https://docs.google.com/spreadsheets/d/18Xm8v3Yn6puWlaFA1ZnbiBxTQmLE_Qt9yuPN1BHqdS8/export?format=csv'
SOURCES={'poses':'1ZVjctFHehJBWIR5-V3tlaFFM6bc70yYg','scans':'1UxwOyIBV2r3dILQg1Yj_DjXGw2cYGgdX'}
CACHE=Path(os.environ.get('STATA_RETURN_CACHE','/tmp/semantic-stata-return'))

def registry():
    files={}
    for kind,folder in SOURCES.items():
        for id,label in items(folder):
            m=re.fullmatch(r'([0-9-]+)_part([0-9]+)_floor2.gt.laser.'+kind+r' Binary',label)
            if m:files.setdefault((m[1],int(m[2])),{})[kind]=id
    raw=urlopen(CSV,timeout=30).read().decode('utf-8-sig')
    logs=list(csv.reader(io.StringIO(raw)))[2:]
    pairs=[]
    for r in logs:
        if len(r)<8 or not r[0].endswith('.bag'):continue
        log=r[0][:-4]; levels=[t.strip() for t in r[6].split(',')]
        if len(levels)<3 or levels[0]!='2' or levels[-1]!='2' or all(x=='2' for x in levels):continue
        start,end=files.get((log,1),{}),files.get((log,len(levels)),{})
        pairs.append(dict(log=log,levels=levels,parts=[1,len(levels)],eligible=set(start)==set(end)==set(SOURCES),files=[start,end]))
    return pairs

def download(arg):
    log,part,kind,id=arg
    path=CACHE/f'{log}_part{part}.{kind}'
    u='https://drive.usercontent.google.com/download?export=download&confirm=t&id='+id
    if not path.exists():
        for attempt in range(3):
            try:
                with urlopen(Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=85) as response, path.with_suffix('.'+kind+'.partial').open('wb') as out:
                    if response.status!=200 or 'html' in response.headers.get('Content-Type',''):raise ValueError((response.status,response.headers.get('Content-Type')))
                    shutil.copyfileobj(response,out)
                path.with_suffix('.'+kind+'.partial').replace(path);break
            except Exception:
                if attempt==2:raise
    h=hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda:fh.read(1<<20),b''):h.update(block)
    return dict(file=path.name,bytes=path.stat().st_size,sha256=h.hexdigest(),public_drive_id=id)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--register',action='store_true');args=parser.parse_args()
    if args.register:
        if (P/'registry.json').exists():raise FileExistsError('Registry already locked')
        (P/'registry.json').write_text(json.dumps(registry(),indent=2)+'\n')
    pairs=json.loads((P/'registry.json').read_text());CACHE.mkdir(exist_ok=True,parents=True)
    jobs=[(r['log'],part,k,id) for r in pairs if r['eligible'] for part,m in zip(r['parts'],r['files']) for k,id in m.items()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:manifest=list(ex.map(download,jobs))
    if (P/'sources.json').exists():
        assert json.loads((P/'sources.json').read_text())==manifest
    else:(P/'sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(len(pairs),len(jobs),sum(m['bytes'] for m in manifest))
if __name__=='__main__':main()
