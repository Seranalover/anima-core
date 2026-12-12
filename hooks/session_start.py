"""Antigravity SessionStart Hook: 注入当前场景契约、激活人设与核心长期档案。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anima_core.distiller import spawn_background_module
from anima_core.engine import AnimaEngine


def main() -> None:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    try:
        raw = sys.stdin.read().strip()
        event = json.loads(raw) if raw else {}
        conv_id = str(event.get("conversationId") or "").strip() or None
        engine = AnimaEngine()
        dream_lock_owner: str | None = None
        try:
            text = engine.build_session_start_context(conversation_id=conv_id)
            dream_lock_owner = engine.claim_dream_lock_if_ready(conversation_id=conv_id)
        finally:
            engine.close()

        if dream_lock_owner:
            spawn_args = ["--lock-owner", dream_lock_owner]
            if conv_id:
                spawn_args.extend(["--conversation-id", conv_id])
            spawn_background_module("anima_core.dreamer", spawn_args, cwd=PROJECT_ROOT)

        if text.strip():
            payload = {
                "injectSteps": [
                    {
                        "systemMessage": {
                            "systemMessage": text,
                        }
                    }
                ]
            }
        else:
            payload = {}
        sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    except Exception as exc:
        sys.stderr.write(f"[anima-session-start] {exc}\n")
        sys.stdout.write("{}")


if __name__ == "__main__":
    main()
