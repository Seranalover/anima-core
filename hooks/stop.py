"""Antigravity Stop Hook: 轮次结束时快速感知情绪信号（非阻塞）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anima_core.engine import AnimaEngine


def main() -> None:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    try:
        raw = sys.stdin.read().strip()
        event = json.loads(raw) if raw else {}
        if event.get("terminationReason") == "NO_TOOL_CALL" and not event.get("continuationActive"):
            user_input = str(event.get("lastUserInput") or "").strip()
            conv_id = str(event.get("conversationId") or "").strip() or None
            if user_input:
                engine = AnimaEngine()
                try:
                    engine.process_turn_end(user_input, conversation_id=conv_id)
                finally:
                    engine.close()
    except Exception as exc:
        sys.stderr.write(f"[anima-stop] {exc}\n")
    finally:
        sys.stdout.write("{}")


if __name__ == "__main__":
    main()
