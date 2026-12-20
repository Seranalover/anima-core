"""Claude Code lifecycle hook wrapper (cwd-independent, no PYTHONPATH required)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
_cur_pp = os.environ.get("PYTHONPATH", "")
if str(PROJECT_ROOT) not in _cur_pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = f"{PROJECT_ROOT}{os.pathsep}{_cur_pp}" if _cur_pp else str(PROJECT_ROOT)

from anima_core.hooks.lifecycle import run_hook_stage


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Anima Core Claude Code lifecycle hook")
    parser.add_argument(
        "stage",
        choices=("session-start", "user-prompt-submit", "stop", "session-end"),
    )
    parser.add_argument("--data-dir", type=str, default=None)
    args = parser.parse_args(argv)
    if args.data_dir:
        os.environ["ANIMA_DATA_DIR"] = str(Path(args.data_dir).expanduser().resolve())
    run_hook_stage(args.stage, host="claude-code")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
