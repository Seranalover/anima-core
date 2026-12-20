"""SessionStart Hook: 注入当前场景契约、激活人设与核心长期档案（支持 Antigravity / Codex）。"""

from __future__ import annotations

from anima_core.hooks.lifecycle import run_hook_stage


def main(host: str = "auto") -> None:
    """Handle SessionStart hook event from stdin."""
    run_hook_stage("session-start", host=host)


if __name__ == "__main__":
    main()
