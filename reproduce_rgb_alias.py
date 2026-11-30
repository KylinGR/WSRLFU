"""Recompute the R17 raw-image alias control from compact native branch statistics."""
import runpy
import sys
from pathlib import Path
p=Path(__file__).resolve().parent/"studies"/"rgb_alias_patrol"
sys.path.insert(0,str(p))
runpy.run_path(str(p/"public_replay.py"),run_name="__main__")
