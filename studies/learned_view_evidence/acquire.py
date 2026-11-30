"""Prospective partitions use the same time/depth registration and native archive access as the previous study."""
import argparse,hashlib,json,os,sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
HERE=Path(__file__).resolve().parent;PREV=HERE.parent/'mobile_view_risk'
sys.path.insert(0,str(PREV))
import source
source.CACHE=Path(os.environ.get('LEARNED_VIEW_FRAMES','/tmp/semantic-learned-view-frames'))
source.ARCHIVES=Path(os.environ.get('LEARNED_VIEW_ARCHIVES','/tmp/semantic-learned-view-archives'))
def guard(part):
    registered=(HERE/'registry.sha256').read_text().split()[0]
    assert hashlib.sha256((HERE/'registry.json').read_bytes()).hexdigest()==registered
    if part!='training':
        from lock_experiment import verify
        verify()
def main():
    p=argparse.ArgumentParser();p.add_argument('part',choices=('training','calibration','test'));p.add_argument('--workers',type=int,default=32)
    a=p.parse_args();guard(a.part);group=json.loads((HERE/'registry.json').read_text())[a.part]
    for idx in range(3):
        missing=[v for v in group if not (source.CACHE/v['video_id']/'source.json').exists()]
        if not missing:break
        with ThreadPoolExecutor(a.workers) as ex:
            tasks={ex.submit(source.fetch,v):v for v in missing};done=0
            for f in as_completed(tasks):
                try:f.result()
                except Exception as e:print('transfer',idx,tasks[f]['video_id'],str(e),flush=True)
                done+=1
                if done%25==0:print('pass',idx,'completed',done,'of',len(missing),flush=True)
    missing=[v['video_id'] for v in group if not(source.CACHE/v['video_id']/'source.json').exists()]
    print(a.part,'ready',len(group)-len(missing),'missing',missing,flush=True)
if __name__=='__main__': main()
