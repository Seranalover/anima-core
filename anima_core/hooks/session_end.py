"""SessionEnd Hook: 记录会话结束并按 TTL 清理过期临时数据（不启动 Dreamer）。"""

from __future__ import annotations

from anima_core.hooks.lifecycle import run_hook_stage


def main(host: str = "auto") -> None:
    """Handle SessionEnd hook event from stdin."""
    run_hook_stage("session-end", host=host)


if __name__ == "__main__":
    main()
