"""Compat wrapper forwarding to anima_core.hooks.pre_invocation."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anima_core.hooks.pre_invocation import _maybe_switch_mode_from_input, main  # noqa: F401

if __name__ == "__main__":
    main()
