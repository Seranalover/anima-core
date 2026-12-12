"""Antigravity Stop Hook: 轮次结束时快速感知情绪信号，并异步派发后台记忆蒸馏（非阻塞）。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anima_core.distiller import extract_latest_assistant_from_transcript, should_distill_turn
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

    cmd = [sys.executable, "-m", "anima_core.distiller", "--payload-file", str(payload_file)]
    kwargs: dict = {
        "cwd": str(PROJECT_ROOT),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        )
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(cmd, **kwargs)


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
                try:
                    d_mode = (engine.config.distill_mode or "auto").strip().lower()
                    is_host_mode = d_mode in ("host", "agent")
                    use_async_distill = (
                        engine.config.auto_capture_memories
                        and d_mode != "off"
                        and not is_host_mode
                        and should_distill_turn(user_input)
                    )
                    engine.process_turn_end(
                        user_input,
                        conversation_id=conv_id,
                        run_auto_capture=(not use_async_distill and not is_host_mode),
                    )
                    data_dir = engine.config.data_dir
                finally:
                    engine.close()

                if use_async_distill:
                    assistant_out = extract_latest_assistant_from_transcript(artifact_dir)
                    _spawn_background_distiller(
                        data_dir=data_dir,
                        user_input=user_input,
                        assistant_output=assistant_out,
                        conversation_id=conv_id,
                    )
    except Exception as exc:
        sys.stderr.write(f"[anima-stop] {exc}\n")
    finally:
        sys.stdout.write("{}")


if __name__ == "__main__":
    main()
