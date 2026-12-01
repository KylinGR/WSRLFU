"""Count repeated experiments and distinct measured dates supporting the longitudinal difference."""
from collections import defaultdict
from pathlib import Path
import gzip,json,sys

def unique(trace):
    runs=json.loads(gzip.decompress(trace.read_bytes()));table={}
    for key,ep in runs.items():
        q,b,mode,room,old=key.split('/')
        tag='/'.join((q,b,mode))
        if mode not in ('partial','continue'):continue
        groups=table.setdefault(tag,defaultdict(set))
        for day in ep['dates'][1:]:
            for name,row in day['rows'].items():
                groups['distinct_followup_room_dates'].add((room,day['date']))
                groups['distinct_followup_room_date_names'].add((room,day['date'],name))
                if row['support'] is None or row['pick'] is not None:continue
                groups['coarse_only_rooms'].add(room)
                groups['coarse_only_windows'].add((room,old))
                groups['coarse_only_physical_room_dates'].add((room,day['date']))
                groups['coarse_only_distinct_room_date_names'].add((room,day['date'],name))
                groups['coarse_only_replay_rows'].add((room,old,day['date'],name))
    return {k:{f:len(s) for f,s in v.items()} for k,v in table.items()}

if __name__=='__main__':
    _,trace,out=sys.argv
    Path(out).write_text(json.dumps(unique(Path(trace)),indent=2,sort_keys=True)+'\n')
