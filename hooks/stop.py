"""Antigravity Stop Hook: 轮次结束时快速感知情绪信号，并异步派发后台记忆蒸馏（非阻塞）。"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anima_core.distiller import (
    extract_latest_assistant_from_transcript,
    is_short_confirmation,
    should_distill_turn,
    spawn_background_module,
)
from anima_core.engine import AnimaEngine


def _spawn_background_distiller(
    *,
    data_dir: Path,
    user_input: str,
    assistant_output: str | None,
    conversation_id: str | None,
) -> None:
    tmp_dir = data_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    payload_file = tmp_dir / f"distill_{uuid.uuid4().hex}.json"
    payload_file.write_text(
        json.dumps(
            {
                "user_input": user_input,
                "assistant_output": assistant_output,
                "conversation_id": conversation_id,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    spawn_background_module(
        "anima_core.distiller",
        ["--payload-file", str(payload_file)],
        cwd=PROJECT_ROOT,
    )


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
            artifact_dir = str(event.get("artifactDirectoryPath") or "").strip() or None
            if user_input:
                engine = AnimaEngine()
                assistant_out: str | None = None
                dream_lock_owner: str | None = None
                try:
                    d_mode = (engine.config.distill_mode or "auto").strip().lower()
                    is_host_mode = d_mode in ("host", "agent")
                    can_async = engine.config.auto_capture_memories and d_mode != "off" and not is_host_mode
                    use_async_distill = False
                    if can_async:
                        if should_distill_turn(user_input):
                            use_async_distill = True
                        elif is_short_confirmation(user_input):
                            assistant_out = extract_latest_assistant_from_transcript(artifact_dir)
                            use_async_distill = should_distill_turn(user_input, assistant_out)
                    engine.process_turn_end(
                        user_input,
                        conversation_id=conv_id,
                        run_auto_capture=(not use_async_distill and not is_host_mode),
                    )
                    dream_lock_owner = engine.claim_dream_lock_if_ready(conversation_id=conv_id)
                    data_dir = engine.config.data_dir
                finally:
                    engine.close()

                if use_async_distill:
                    if assistant_out is None:
                        assistant_out = extract_latest_assistant_from_transcript(artifact_dir)
                    _spawn_background_distiller(
                        data_dir=data_dir,
                        user_input=user_input,
                        assistant_output=assistant_out,
                        conversation_id=conv_id,
                    )
                if dream_lock_owner:
                    spawn_args = ["--lock-owner", dream_lock_owner]
                    if conv_id:
                        spawn_args.extend(["--conversation-id", conv_id])
                    spawn_background_module("anima_core.dreamer", spawn_args, cwd=PROJECT_ROOT)
    except Exception as exc:
        sys.stderr.write(f"[anima-stop] {exc}\n")
    finally:
        sys.stdout.write("{}")


if __name__ == "__main__":
    main()
