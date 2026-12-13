"""Antigravity PreInvocation Hook: 每轮首次模型调用前混合检索相关记忆与情绪快照。"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from anima_core.engine import AnimaEngine

_MODE_CMD_RE = re.compile(
    r"^[#/]animacore\s+(work|daily|rp)(?:\s+([^\s]+))?(?:\s+(.*))?$",
    re.IGNORECASE | re.DOTALL,
)
_PREFIX_CMD_RE = re.compile(r"^[#/]animacore\s+(work|daily|rp)(?=\s|$)", re.IGNORECASE)


def _maybe_switch_mode_from_input(
    engine: AnimaEngine,
    user_input: str,
    *,
    conversation_id: str | None = None,
) -> tuple[str, str | None]:
    """支持通过 /animacore work|daily|rp（或 #animacore ...）前缀直接切模式，免去 MCP 授权与命令冲突。"""
    stripped = user_input.strip()
    if not stripped.startswith(("#", "/")):
        return user_input, None
    if not _PREFIX_CMD_RE.match(stripped):
        return user_input, None

    m = _MODE_CMD_RE.match(stripped)
    if not m:
        return user_input, None

    target_scenario = m.group(1).lower()
    arg2 = m.group(2)
    rest = (m.group(3) or "").strip()

    known_personas = {p.persona_id for p in engine.storage.list_personas()}
    target_persona: str | None = None
    query_text = rest

    if arg2:
        if arg2.lower() == "none" or arg2 in known_personas:
            target_persona = "none" if arg2.lower() == "none" else arg2
        else:
            query_text = f"{arg2} {rest}".strip() if rest else arg2

    if target_scenario in ("daily", "rp") and target_persona is None:
        current_pid = engine.personas.get_active_persona_id(
            engine.config.default_persona, conversation_id=conversation_id
        )
        if (not current_pid or current_pid == "none") and len(known_personas) == 1:
            target_persona = next(iter(known_personas))

    res = engine.switch_scenario(
        target_scenario, persona_id=target_persona, conversation_id=conversation_id
    )
    notice = f"[钩子自动切换] 已切换至 scenario={res['scenario']}, persona={res['persona_id']}"
    return query_text, notice


def _bump_turn_index(artifact_dir: str | None, conversation_id: str) -> int:
    if not artifact_dir or not conversation_id:
        return 0
    try:
        scratch = Path(artifact_dir) / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        state_file = scratch / ".anima_hook_state.json"
        data = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
        turn = int(data.get(conversation_id, -1)) + 1
        data[conversation_id] = turn
        state_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return turn
    except Exception:
        return 0


def main() -> None:
    """Handle PreInvocation hook event from stdin and emit injectSteps JSON."""
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    try:
        raw = sys.stdin.read().strip()
        event = json.loads(raw) if raw else {}

        # 仅在每轮首次调用模型时注入，避免多轮工具调用重复注入
        if int(event.get("invocationNum", 0)) != 0:
            sys.stdout.write("{}")
            return

        user_input = str(event.get("lastUserInput") or "").strip()
        if not user_input:
            sys.stdout.write("{}")
            return

        conv_id = str(event.get("conversationId") or "").strip() or None
        artifact_dir = event.get("artifactDirectoryPath")
        turn_index = _bump_turn_index(artifact_dir, conv_id or "default")

        engine = AnimaEngine()
        try:
            prev_sess = engine.storage.get_session_state(conv_id) if conv_id else None
            is_first_turn = (
                turn_index == 0
                if artifact_dir
                else (prev_sess is None or prev_sess.turn_count == 0)
            )
            query_text, switch_notice = _maybe_switch_mode_from_input(
                engine, user_input, conversation_id=conv_id
            )
            context_text = engine.build_turn_context(
                query_text,
                turn_index=turn_index,
                session_id=conv_id or "default",
                conversation_id=conv_id,
                include_session_start=is_first_turn,
            )
            if switch_notice:
                context_text = f"{switch_notice}\n\n{context_text}" if context_text else switch_notice
        finally:
            engine.close()

        if context_text.strip():
            payload = {
                "injectSteps": [
                    {
                        "systemMessage": {
                            "systemMessage": context_text,
                        }
                    }
                ],
                "terminationBehavior": "",
            }
        else:
            payload = {}
        sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    except Exception as exc:
        sys.stderr.write(f"[anima-pre-invocation] {exc}\n")
        sys.stdout.write("{}")


if __name__ == "__main__":
    main()
