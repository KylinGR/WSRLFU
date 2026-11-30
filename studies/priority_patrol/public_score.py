"""Run the original numerical scorer with its analysis and data fingerprints independently checked."""
import sys
from pathlib import Path
import collect,evaluate
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from reproduce import verify_models
if __name__=='__main__':
    collect.check=verify_models
    evaluate.main()
