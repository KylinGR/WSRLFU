"""Explicitly pass an empty supporting set to the frozen empty-model fallback for the first calendar day."""
from datetime import datetime,timezone
import json,sys
import chronology
from source import H,sha,dump
x={'chronology_lock.json':sha(H/'chronology_lock.json'),'chronology_empty.py':sha(H/'chronology_empty.py')}
if sys.argv[1:] == ['lock']:
    assert not (H/'chronology.json').exists() and not (H/'chronology_empty_lock.json').exists()
    dump(H/'chronology_empty_lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha256=x,
        reason='The first run failed in its first, zero-eligible-archive epoch before evaluating any complete or partial decision. selector falls through on an empty archive. Calling the predeclared empty fallback requires passing [] to Problem, whose choose returns none. The prior protocol, source hashes, cohort, hypotheses and comparisons remain in place.'))
else:
    assert json.loads((H/'chronology_empty_lock.json').read_bytes())['sha256']==x
    old=chronology.exp.selector
    chronology.exp.selector=lambda rows,age,speed:old(rows,age,speed) if rows else []
    chronology.main()
