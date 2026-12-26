"""Load the point editor's shared image catalog and exclusion rules."""
import sys
import importlib.util
import config


def load_tool():
    path = config.ROOT / "work-rs-data2/points_tool/points_tool.py"
    spec = importlib.util.spec_from_file_location("turva_points_editor", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
