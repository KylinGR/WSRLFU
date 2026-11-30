"""Decode only the explicitly requested category from a released Robot@Home annotation."""
from collections import Counter
import re
import numpy as np

ALIASES={
    'door':{'door','double_door','sliding_door'},'window':{'window'},
    'chair':{'chair','armchair','office_chair','dining_chair'},
    'table':{'table','dining_table','coffee_table','side_table'},
    'sofa':{'sofa','couch'},'picture':{'picture','painting','picture_frame','photo_frame'},
    'pillow':{'pillow','cushion'},'lamp':{'lamp','ceiling_lamp','table_lamp','floor_lamp'},
}
def parse(buf):
    lines=buf.splitlines()
    i=next(i for i,l in enumerate(lines) if l.strip() and not l.startswith(b'#'))
    n=int(lines[i]);names={}
    for l in lines[i+1:i+1+n]:
        idx,name=l.split(None,1);names[int(idx)]=re.sub(r'_\d+$','',name.decode().lower().strip())
    vals=lines[i+1+n:]
    mask=np.rot90(np.fromstring(b' '.join(vals),dtype=np.int64,sep=' ').reshape(len(vals),-1))
    if mask.shape==(320,244):mask=mask[:,2:-2]
    assert mask.shape==(320,240), mask.shape
    return mask,names

def receipt(parsed,target):
    mat,names=parsed;coverage=float(np.count_nonzero(mat)/mat.size);any_target=False;largest=0;good=0
    for idx,n in names.items():
        if n not in ALIASES[target]:continue
        y,x=np.where((mat & (1<<idx))!=0)
        if not len(x):continue
        any_target=True;largest=max(largest,len(x))
        good+=int(len(x)>=256 and np.ptp(y)+1>=12 and np.ptp(x)+1>=12)
    state_at=lambda c:1 if good else -1 if not any_target and coverage>=c else 0
    return {'state':state_at(.75),'tight':state_at(.90),'loose':state_at(.50),'coverage':round(coverage,6),'qualifying_instances':good,'max_pixels':largest}
