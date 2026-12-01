"""Frozen services, costs, splits and all distinct required acquisition trajectories."""
from itertools import product
SERVICES={'free-clock':(0,0),'equal4':(4,4),'equal12':(12,12),'late12':(0,12),'dock-only':(4,None)}
SEEDS={'dev':1810111031,'fit':1810211031,'test':1810311031,'live':1810411031}
SIZES={'dev':1,'fit':6,'test':12,'live':3}
MOTORS=('pass','wait','descend')
METHODS=('joint','one_step','legacy','prefetch','never','midpoint')
def trajectory_keys():
    delays=set()
    for early,late in SERVICES.values():
        for n,m in product(range(3),repeat=2):
            if n+m<=2 and (late is not None or m==0):
                delays.add((early*n,(late or 0)*m))
    direct=[(False,r,0,p) for r in sorted({r for r,s in delays}) for p in MOTORS]
    side=[(True,r,s,p) for r,s in sorted(delays) for p in MOTORS]
    return direct+side
