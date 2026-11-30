"""Remove all physical images, boxes, world coordinates and instance labels from the complete-tree audit."""
import argparse,gzip,json
from pathlib import Path
from planner import NODES
from package_numeric import write
def prepare(trees,live,output):
 out=[]
 for file in sorted(trees.glob('*/*.json')):
  row=json.loads(file.read_bytes());l=json.loads((live/row['scene']/file.name).read_bytes())
  classes=('chair','plant','sofa','tv');fields=['pixels','segmentation','pose'];tables={k:{} for k in fields}
  def anon(x):
   data=[]
   for field in fields:
    val=json.dumps(x[field],separators=(',',':'))
    t=tables[field];t.setdefault(val,len(t));data.append(t[val])
   return data
  entries=[]
  for path in NODES:
   r=row['paths'][path];entries.append([r['symbol'],[bool(r['source'].get(c)) for c in classes],[r['localized'][c] for c in classes],r['travel'],anon(r)])
  purchased={k:[v['symbol'],[v['localized'][c] for c in classes],anon(v)] for k,v in l['paths'].items()}
  jobs={k:[v['supported'],v['unsupported']] for k,v in l['jobs'].items() if k.endswith('/specific')}
  out.append([row['scene'],row['seed'],entries,purchased,jobs])
 write(output,out)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('trees',type=Path);p.add_argument('live',type=Path);p.add_argument('out',type=Path);a=p.parse_args();prepare(a.trees,a.live,a.out)
