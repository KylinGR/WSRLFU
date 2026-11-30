"""Bridge the serialized pass-number field to the preregistered reporting name."""
import argparse,json
from pathlib import Path
def adapt(source,out):
    records=json.loads(source.read_bytes())
    for row in records.values():
        assert 'pass' not in row or row['pass']==row['passnum']
        row['pass']=row['passnum']
    out.write_text(json.dumps(records,separators=(',',':'))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();adapt(a.source,a.out)
