#!/usr/bin/env python3
"""
Start the graphical interface.

    python d2d_gui.py                    # on the current folder
    python d2d_gui.py runs/pbe -s cp2k   # on a folder, with a code chosen

The window is optional: everything it does can be done from a terminal with
plot_thermo.py, and the library itself never imports it.
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    from d2d.gui import main
except ModuleNotFoundError:  # not installed: run against the repo it sits in
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from d2d.gui import main


if __name__ == "__main__":
    raise SystemExit(main())
