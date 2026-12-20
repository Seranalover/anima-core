"""Stop Hook: 轮次结束时捕获 Turn、感知情绪信号并持久化派发后台蒸馏（支持 Antigravity / Codex）。"""

from __future__ import annotations

from anima_core.hooks.lifecycle import run_hook_stage


def main(host: str = "auto") -> None:
    """Handle Stop hook event from stdin."""
    run_hook_stage("stop", host=host)


if __name__ == "__main__":
    main()
