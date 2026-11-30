"""Deterministic online map: a forward traversal closes both unbought origin ports."""
from planner import ORDERS,claim,contextual,token,valid

def run(model,q,policy,path_m,read):
    readings={'F':read('F')}
    actor=model.actor(q,contextual(readings['F']),path_m,policy)
    h={};steps=[];away=False
    while True:
        act=actor(h)
        if act in ('defer','submit'):
            break
        if away or act not in 'LRM' or act in h:raise ValueError((act,h))
        readings[act]=read(act);h[act]=token(readings[act]);steps.append(act)
        if act=='M':away=True
    a,cert=claim(ORDERS[q],h) if act=='submit' else (None,())
    if act=='submit' and a is None:raise ValueError('No proof for claim')
    return dict(q=q,policy=policy,query_views=steps,purchased=list(readings),readings=readings,
                response=a,certificate=list(cert),meters=path_m if away else 0.)

def outcome(r,gold):
    a=r['response']
    if a is None:return 'defer'
    for k in r['certificate']:
        if not valid(r['readings'][k],gold[k]):return 'unsupported'
    return 'supported'
