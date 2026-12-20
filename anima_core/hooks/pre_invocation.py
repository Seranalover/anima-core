"""PreInvocation / UserPromptSubmit Hook: 每轮注入混合检索记忆与情绪快照（支持 Antigravity / Codex）。"""

from __future__ import annotations

from anima_core.hooks.lifecycle import (
    _maybe_switch_mode_from_input,  # noqa: F401
    run_hook_stage,
)


def main(host: str = "auto") -> None:
    """Handle PreInvocation or UserPromptSubmit hook event from stdin."""
    run_hook_stage("pre-invocation", host=host)


if __name__ == "__main__":
    main()
