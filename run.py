#!/usr/bin/env python3
"""Zero-install entry point.

    python run.py run applications.csv -k 25 -o out/

No pip install required, and it works whether the archive kept the src/
layout or flattened the modules to the root.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import ensure_importable  # noqa: E402

ensure_importable(__file__)
from exposure_select.cli import main  # noqa: E402

raise SystemExit(main())
