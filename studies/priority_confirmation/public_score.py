"""The released scorer's original numerical entry point, with public input validation."""
import json,sys
from pathlib import Path
from score import evaluate
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from reproduce import verify_models
if __name__=='__main__':
    verify_models()
    (here/'results.json').write_text(json.dumps(evaluate(),indent=2)+'\n')
