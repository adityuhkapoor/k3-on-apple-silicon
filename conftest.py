"""Repository test bootstrap.

The legacy experiment package is intentionally imported as a top-level
``experiments`` package by its tests.  Keep that compatibility import path
available for ordinary project-root pytest invocations; production launchers
still use explicit package paths.
"""

from __future__ import annotations

import sys
from pathlib import Path


_K3_ROOT = str(Path(__file__).resolve().parent / "k3_probe")
if _K3_ROOT not in sys.path:
    sys.path.insert(0, _K3_ROOT)
