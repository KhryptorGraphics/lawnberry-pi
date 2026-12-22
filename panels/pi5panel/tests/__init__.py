"""Tests for the pi5panel package.

The test modules import their helpers as top-level modules (`from fakes import ...`), so
`python3 -m unittest discover -s tests` works from inside the panel directory. Adding this
directory to sys.path keeps that import style working when discovery starts at the
repository root with `python3 -m unittest discover -s panels/pi5panel/tests -t panels/pi5panel`.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
