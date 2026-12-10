"""启动 Anima Core 独立本地 Web 控制台（默认 http://127.0.0.1:8765）。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anima_core.web_ui import main

if __name__ == "__main__":
    main()
