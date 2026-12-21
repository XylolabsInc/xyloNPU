# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Run a script with DEVICE selecting a stock tinygrad device."""

import os
import runpy
import sys
from pathlib import Path

from . import use


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: DEVICE=ARIES|DXM1|CPU xylo-run script.py [args...]")
    sys.argv.pop(0)
    script = Path(sys.argv[0]).resolve()
    sys.path.insert(0, str(script.parent))
    with use(os.getenv("DEVICE", "CPU")):
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
