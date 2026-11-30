"""Actions use only field values in the two purchased agreeing optical packets."""
from functools import lru_cache

ORDERS = {'lowest':(1,2,3),'highest':(3,2,1)}

def physical_answer(world, order):
    for floor in order:
        if (world >> (2*(floor-1))) & 3:
            return floor
    return 0

def observations(receipts):
    fields = [-1]*6
    for acquisition in receipts:
        start = 2*(acquisition['floor']-1)
        for j,value in enumerate(acquisition['bits']):
            if value in (0,1):
                fields[start+j] = value
    return tuple(fields)

@lru_cache(None)
def possible(fields, order):
    return frozenset(physical_answer(w,order) for w in range(64) if all(
        bit==-1 or (w>>j)&1==bit for j,bit in enumerate(fields)))

def reply(receipts, order):
    options = possible(observations(receipts), order)
    return next(iter(options)) if len(options)==1 else None

def needs_origin(receipts, order):
    return reply(receipts, order) is None
