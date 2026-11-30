"""Reconstruct all opportunity ceilings from acquisition symbols, support bits and local equivalence classes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip,json,argparse
from planner import NODES
from full_tree_attribution import inspect
from ceiling import run
HERE=Path(__file__).resolve().parent
CLASSES=('chair','plant','sofa','tv')
def restore(data,location):
 for scene,seed,entries,purchases,jobs in json.loads(gzip.decompress(data.read_bytes())):
  full={};bought={}
  for path,(sym,source,loc,move,equiv) in zip(NODES,entries):
   full[path]={'symbol':sym,'source':dict(zip(CLASSES,source)),'localized':dict(zip(CLASSES,loc)),'travel':move,'pixels':equiv[0],'segmentation':equiv[1],'pose':equiv[2]}
  for path,(sym,loc,equiv) in purchases.items():
   bought[path]={'symbol':sym,'localized':dict(zip(CLASSES,loc)),'pixels':equiv[0],'segmentation':equiv[1],'pose':equiv[2]}
  for d,body in [('full',{'paths':full}),('live',{'paths':bought,'jobs':{k:{'supported':v[0],'unsupported':v[1]} for k,v in jobs.items()}})]:
   target=location/d/scene/(str(seed)+'.json');target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps({'scene':scene,'seed':seed,**body},separators=(',',':')))
def check(data):
 with TemporaryDirectory() as tmp:
  loc=Path(tmp);restore(data,loc)
  attribution=inspect(loc/'full',loc/'live',HERE/'fit.json');ceil=run(loc/'full')
  assert attribution==json.loads((HERE/'attribution.json').read_bytes()) and ceil==json.loads((HERE/'ceiling.json').read_bytes())
  from availability_value import opportunity
  value=opportunity(loc/'full',HERE/'fit.json');assert value==json.loads((HERE/'availability_value.json').read_bytes())
  from branch_pool import anonymous,run as pooling
  branches=pooling(anonymous(data));assert branches==json.loads((HERE/'branch_pool.json').read_bytes())
  return {'status':'passed','post_hoc_opportunity':value,'branch_pool':branches['all'],'exact_tree_ceiling':attribution['jobs'],'scope':attribution['scope'],'native_reintegration_matches':attribution['native_tree_replay']}
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=HERE/'public/full_tree.json.gz');a=p.parse_args();print(json.dumps(check(a.data),indent=2))
