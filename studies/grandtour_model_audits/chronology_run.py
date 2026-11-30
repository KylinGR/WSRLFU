"""Complete the chronology stress check, treating unobserved count categories as literal zero."""
from datetime import datetime,timezone
from collections import Counter
import json,runpy,sys
import chronology
from source import H,sha,dump
d={f:sha(H/f) for f in ('chronology_empty_lock.json','chronology_run.py')}
if sys.argv[1:]==['lock']:
    assert not (H/'chronology.json').exists() and not (H/'chronology_zero_count_lock.json').exists()
    dump(H/'chronology_zero_count_lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha256=d,
        reason='The first empty archive always declines. It has zero positive and negative receipts. The frozen replay omits unused count keys from its dict. The first-epoch output formatting stopped at the missing positive key before any later fold or comparison. Fill unobserved Counter categories with their exact value zero, without altering decisions or any observed count.'))
else:
    assert json.loads((H/'chronology_zero_count_lock.json').read_bytes())['sha256']==d
    replay=chronology.exp.replay
    def with_zeros(*args,**kwargs):
        r=replay(*args,**kwargs);r['totals']=Counter(r['totals']);return r
    chronology.exp.replay=with_zeros
    runpy.run_path(str(H/'chronology_empty.py'),run_name='__main__')
