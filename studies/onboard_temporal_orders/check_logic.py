"""Audit all three-state evidence patterns without touching any imagery or simulator state."""
import ast,itertools,json
from pathlib import Path
here=Path(__file__).resolve().parent
tree=ast.parse((here/'mission.py').read_text())
names={'signed_answer','enumerate_answer','merge'}
keep=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
scope={'product':itertools.product};exec(compile(ast.Module(body=keep,type_ignores=[]),'mission.py','exec'),scope)
cases=pre=post=conflicts=0
for old,far,target in itertools.product((-1,0,1),(-1,0,1),(0,1)):
    eligible=[(a,b) for a,b in itertools.product((0,1),repeat=2) if (a==old or old==-1) and (b==far or far==-1)]
    terminal={int(target in v) for v in eligible};answer=terminal.pop() if len(terminal)==1 else -1
    assert scope['signed_answer'](old,far,target)==scope['enumerate_answer'](old,far,target)==answer
    own=answer==-1 and far==-1
    four=answer==-1 and far==-1 and any(scope['enumerate_answer'](old,b,target)>=0 for b in (0,1))
    assert own==four;pre+=1
    for near in (-1,0,1):
        seen=set(v for v in (far,near) if v>=0);conflicts+=int(len(seen)==2)
        cur=next(iter(seen)) if len(seen)==1 else -1
        assert scope['merge'](far,near)==cur
        assert scope['signed_answer'](old,cur,target)==scope['enumerate_answer'](old,cur,target)
        post+=1
out=dict(initial_patterns=pre,after_patterns=post,contradictory_current_patterns=conflicts,failures=0)
(here/'logic_audit.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
