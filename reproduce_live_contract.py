"""Reproduce the matched online forecast and receipt dispatches."""
import runpy,sys
from pathlib import Path
folder=Path(__file__).resolve().parent/"studies"/"live_contract_choice"
sys.path.insert(0,str(folder))
runpy.run_path(str(folder/"replay.py"),run_name="__main__")
