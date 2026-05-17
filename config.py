# d2d/config.py
from pathlib import Path
import tomllib   # stdlib in Python 3.11+

_DEFAULT_CONFIG = {
    "paths": {},
    "defaults": {"functional": "PBE", "energy_unit": "eV"},
    "plotting": {"backend": "matplotlib", "dpi": 300},
}

def load_config() -> dict:
    path = Path.home() / ".d2d" / "config.toml"
    if not path.exists():
        return _DEFAULT_CONFIG
    with open(path, "rb") as f:
        user = tomllib.load(f)
    return {**_DEFAULT_CONFIG, **user}   # user overrides defaults

CONFIG = load_config()   # loaded once at import time