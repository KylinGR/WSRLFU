import argparse,json,os,sys
from pathlib import Path
from registry import HERE,SRC,PREV,guard
os.environ['LEARNED_VIEW_FRAMES']='/tmp/semantic-issued-frames'
os.environ['LEARNED_VIEW_ARCHIVES']='/tmp/semantic-issued-archives'
os.environ['LEARNED_VIEW_FEATURES']='/tmp/semantic-issued-features'
sys.path.insert(0,str(SRC))
import acquire
def run():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('fetch','views','score'));p.add_argument('part',choices=('calibration','test'))
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--device',default='cuda:0');p.add_argument('--workers',type=int,default=32)
    a=p.parse_args();guard(a.part);acquire.HERE=HERE;acquire.guard=guard
    if a.stage=='fetch':
        sys.argv=[sys.argv[0],a.part,'--workers',str(a.workers)];acquire.main()
    elif a.stage=='views':
        import views
        views.HERE=HERE;views.guard=guard;views.run(a)
    else:
        import model
        assert (HERE/'observer.joblib').resolve()==(PREV/'observer.joblib').resolve()
        model.HERE=HERE;model.guard=guard;model.output(a.part)
if __name__=='__main__':run()
