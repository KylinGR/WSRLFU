"""The two native scene files share a historical module basename."""
import importlib.util

def load_moved(studies):
    path=studies/'matched_station_move/scene.py'
    spec=importlib.util.spec_from_file_location('matched_station_geometry',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MovedBuilding
