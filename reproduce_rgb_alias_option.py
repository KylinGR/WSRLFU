"""Recompute voluntary purchase against equally fitted blind and direct policies."""
from pathlib import Path
import runpy,sys
folder=Path(__file__).resolve().parent/"studies"/"rgb_alias_option"
sys.path.insert(0,str(folder))
runpy.run_path(str(folder/"public_replay.py"),run_name="__main__")
