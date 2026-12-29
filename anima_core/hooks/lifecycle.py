"""统一宿主生命周期编排器与协议适配器（Antigravity / Codex）。"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from anima_core.distiller import (
    extract_latest_assistant_from_transcript,
    is_short_confirmation,
    should_distill_turn,
    spawn_background_module,
)
from anima_core.engine import AnimaEngine

_MODE_CMD_RE = re.compile(
    r"^[#/]animacore\s+(work|daily|rp)(?:\s+([^\s]+))?(?:\s+(.*))?$",
    re.IGNORECASE | re.DOTALL,
)
_PREFIX_CMD_RE = re.compile(r"^[#/]animacore\s+(work|daily|rp)(?=\s|$)", re.IGNORECASE)

_VALID_SESSION_SOURCES = frozenset({"startup", "resume", "clear", "compact"})


# ── 标准生命周期事件与结果模型（强类型，禁止混用输出协议） ──


@dataclass(frozen=True)
class SessionStartEvent:
    host: str
    session_id: str | None
    conversation_id: str | None
    source: str = "startup"  # startup | resume | clear | compact


@dataclass(frozen=True)
class TurnStartEvent:
    host: str
    session_id: str | None
    conversation_id: str | None
    turn_id: str | None
    user_input: str
    artifact_dir: str | None = None
    should_skip: bool = False


@dataclass(frozen=True)
class TurnEndEvent:
    host: str
    session_id: str | None
    conversation_id: str | None
    turn_id: str | None
    user_input: str | None = None
    assistant_output: str | None = None
    artifact_dir: str | None = None
    transcript_path: str | None = None
    should_skip: bool = False


@dataclass(frozen=True)
class SessionEndEvent:
    host: str
    session_id: str | None
    conversation_id: str | None
    reason: str = ""


@dataclass(frozen=True)
class SessionStartResult:
    context_text: str = ""


@dataclass(frozen=True)
class TurnStartResult:
    context_text: str = ""


@dataclass(frozen=True)
class TurnEndResult:
    captured: bool = False
    distill_queued: bool = False


@dataclass(frozen=True)
class SessionEndResult:
    recorded: bool = False


# ── 公共辅助函数 ──


def _maybe_switch_mode_from_input(
    engine: AnimaEngine,
    user_input: str,
    *,
    conversation_id: str | None = None,
    allow_escaped_hash: bool = False,
) -> tuple[str, str | None]:
    """支持通过 /animacore 或 #animacore 前缀直接切模式，免去 MCP 授权与命令冲突。"""
    stripped = user_input.strip()
    if allow_escaped_hash and stripped.startswith(r"\#"):
        stripped = stripped[1:]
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


def _bump_artifact_turn_index(artifact_dir: str | None, conversation_id: str) -> int:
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


def _codex_text(content: Any, *, exclude_workspace_context: bool = False) -> str:
    if isinstance(content, str):
        blocks = [content]
    elif isinstance(content, list):
        blocks = [
            part["text"] for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
            and part.get("type", "text") in ("text", "Text", "input_text", "output_text")
        ]
    else:
        return ""
    if exclude_workspace_context:
        prefixes = ("# AGENTS.md instructions", "<environment_context>", "<INSTRUCTIONS>")
        blocks = [block for block in blocks if not block.lstrip().startswith(prefixes)]
    return "\n".join(blocks).strip()


def _codex_turn_messages(
    tail: str, turn_id: str | None, *, truncated: bool
) -> tuple[str | None, str | None]:
    """只恢复最后一个回合。工具创建的桌面会话可能完全没有用户发言。"""
    user = assistant = None
    current_id = None
    explicit_user = False
    for line in tail.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        payload = record.get("payload", record)
        if not isinstance(payload, dict):
            continue
        kind = record.get("type")
        event = payload.get("type")
        row_id = payload.get("turn_id")
        if kind == "event_msg" and event == "task_started":
            current_id = row_id
            user = assistant = None
            explicit_user = False
            continue
        if kind == "turn_context":
            if row_id and row_id != current_id:
                current_id = row_id
                user = assistant = None
                explicit_user = False
            continue
        if row_id and (turn_id or current_id) and row_id != (turn_id or current_id):
            continue
        # Without a visible boundary, only an explicit match can identify a
        # message in a requested turn or a transcript fragment.
        if current_id is None and (turn_id or truncated) and (not row_id or row_id != turn_id):
            continue

        if kind == "event_msg" and event == "item_completed":
            item = payload.get("item")
            if not isinstance(item, dict) or item.get("type") not in ("UserMessage", "AgentMessage"):
                continue
            role = "user" if item["type"] == "UserMessage" else "assistant"
            text = _codex_text(item.get("content"))
        elif kind == "event_msg" and event in ("user_message", "agent_message"):
            role = "user" if event == "user_message" else "assistant"
            text = _codex_text(payload.get("message"))
        elif kind in (None, "message", "response_item") and event in (None, "message"):
            role = payload.get("role")
            text = _codex_text(
                payload.get("content") or payload.get("text") or payload.get("message"),
                exclude_workspace_context=role == "user",
            )
        else:
            continue

        if role == "user":
            from_user_event = kind == "event_msg"
            if not text:
                continue
            if from_user_event or not explicit_user:
                user = text[:2000]
                assistant = None
                explicit_user = from_user_event
        elif role == "assistant" and text:
            assistant = text[:1200]

    if turn_id and current_id and turn_id != current_id:
        return None, None
    return user, assistant


def extract_latest_messages_from_transcript_file(
    transcript_path: str | None, *, host: str = "generic", turn_id: str | None = None
) -> tuple[str | None, str | None]:
    """仅作第三级辅助恢复：从通用 JSONL transcript 尾部尝试提取最近一条 user / assistant 文本。"""
    if not transcript_path:
        return None, None
    path = Path(transcript_path)
    if not path.is_file():
        return None, None
    try:
        size = path.stat().st_size
        truncated = size > 131072
        with path.open("rb") as fh:
            if truncated:
                fh.seek(size - 131072)
            tail = fh.read().decode("utf-8", errors="ignore")
        if host == "codex":
            return _codex_turn_messages(tail, turn_id, truncated=truncated)
        last_user: str | None = None
        last_assistant: str | None = None
        for line in reversed(tail.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else obj
            role = str(payload.get("role") or obj.get("role") or obj.get("sender") or "").lower()
            content = payload.get("content") or payload.get("text") or payload.get("message") or obj.get("content") or obj.get("text") or ""
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict):
                        txt = item.get("text") or item.get("input_text") or item.get("output_text") or ""
                        if txt:
                            parts.append(str(txt))
                    elif isinstance(item, str):
                        parts.append(item)
                content = " ".join(parts)
            text = str(content).strip()
            if not text:
                continue
            if role == "assistant" and last_assistant is None:
                last_assistant = text[:1200]
            elif role == "user" and last_user is None:
                last_user = text[:2000]
            if last_user is not None and last_assistant is not None:
                break
        return last_user, last_assistant
    except Exception:
        return None, None


# ── 宿主检测与协议适配器 ──


def detect_host(raw_event: dict[str, Any], host: str = "auto") -> str:
    h = (host or "auto").strip().lower()
    if h in ("antigravity", "agy"):
        return "antigravity"
    if h == "codex":
        return "codex"
    if h in ("claude-code", "claude", "claude_code"):
        return "claude-code"
    codex_markers = (
        "hook_event_name",
        "session_id",
        "prompt",
        "last_assistant_message",
        "stop_hook_active",
        "transcript_path",
        "turn_id",
    )
    if any(k in raw_event for k in codex_markers):
        return "codex"
    return "antigravity"


class AntigravityAdapter:
    """Antigravity Hook 协议适配器（保持与历史版本逐字节兼容）。"""

    host_name = "antigravity"

    def parse_session_start(self, raw: dict[str, Any]) -> SessionStartEvent:
        conv_id = str(raw.get("conversationId") or "").strip() or None
        return SessionStartEvent(
            host=self.host_name,
            session_id=conv_id,
            conversation_id=conv_id,
            source="startup",
        )

    def parse_turn_start(self, raw: dict[str, Any]) -> TurnStartEvent:
        should_skip = int(raw.get("invocationNum", 0)) != 0
        user_input = str(raw.get("lastUserInput") or "").strip()
        if not user_input:
            should_skip = True
        conv_id = str(raw.get("conversationId") or "").strip() or None
        artifact_dir = str(raw.get("artifactDirectoryPath") or "").strip() or None
        return TurnStartEvent(
            host=self.host_name,
            session_id=conv_id,
            conversation_id=conv_id,
            turn_id=None,
            user_input=user_input,
            artifact_dir=artifact_dir,
            should_skip=should_skip,
        )

    def parse_turn_end(self, raw: dict[str, Any]) -> TurnEndEvent:
        should_skip = not (
            raw.get("terminationReason") == "NO_TOOL_CALL"
            and not raw.get("continuationActive")
        )
        user_input = str(raw.get("lastUserInput") or "").strip() or None
        if not user_input:
            should_skip = True
        conv_id = str(raw.get("conversationId") or "").strip() or None
        artifact_dir = str(raw.get("artifactDirectoryPath") or "").strip() or None
        return TurnEndEvent(
            host=self.host_name,
            session_id=conv_id,
            conversation_id=conv_id,
            turn_id=None,
            user_input=user_input,
            assistant_output=None,
            artifact_dir=artifact_dir,
            transcript_path=None,
            should_skip=should_skip,
        )

    def parse_session_end(self, raw: dict[str, Any]) -> SessionEndEvent:
        conv_id = str(raw.get("conversationId") or "").strip() or None
        return SessionEndEvent(
            host=self.host_name,
            session_id=conv_id,
            conversation_id=conv_id,
            reason=str(raw.get("reason") or ""),
        )

    def render_session_start(self, result: SessionStartResult) -> dict[str, Any]:
        if result.context_text.strip():
            return {
                "injectSteps": [
                    {
                        "systemMessage": {
                            "systemMessage": result.context_text,
                        }
                    }
                ],
                "terminationBehavior": "",
            }
        return {}

    def render_turn_start(self, result: TurnStartResult) -> dict[str, Any]:
        if result.context_text.strip():
            return {
                "injectSteps": [
                    {
                        "systemMessage": {
                            "systemMessage": result.context_text,
                        }
                    }
                ],
                "terminationBehavior": "",
            }
        return {}

    def render_turn_end(self, result: TurnEndResult) -> dict[str, Any]:
        return {}

    def render_session_end(self, result: SessionEndResult) -> dict[str, Any]:
        return {}


class CodexAdapter:
    """OpenAI Codex CLI Hook 协议适配器（各事件独立输入/输出协议）。"""

    host_name = "codex"
    session_prefix = "codex"

    @classmethod
    def _conv_id(cls, session_id: str | None) -> str | None:
        sid = (session_id or "").strip()
        return f"{cls.session_prefix}:{sid}" if sid else None

    def parse_session_start(self, raw: dict[str, Any]) -> SessionStartEvent:
        sid = str(raw.get("session_id") or "").strip() or None
        src = str(raw.get("source") or "startup").strip().lower()
        if src not in _VALID_SESSION_SOURCES:
            src = "startup"
        return SessionStartEvent(
            host=self.host_name,
            session_id=sid,
            conversation_id=self._conv_id(sid),
            source=src,
        )

    def parse_turn_start(self, raw: dict[str, Any]) -> TurnStartEvent:
        sid = str(raw.get("session_id") or "").strip() or None
        tid = str(raw.get("turn_id") or "").strip() or None
        prompt = str(raw.get("prompt") or "").strip()
        return TurnStartEvent(
            host=self.host_name,
            session_id=sid,
            conversation_id=self._conv_id(sid),
            turn_id=tid,
            user_input=prompt,
            artifact_dir=None,
            should_skip=not bool(prompt),
        )

    def parse_turn_end(self, raw: dict[str, Any]) -> TurnEndEvent:
        sid = str(raw.get("session_id") or "").strip() or None
        tid = str(raw.get("turn_id") or "").strip() or None
        stop_active = bool(raw.get("stop_hook_active", False))
        prompt = str(raw.get("prompt") or "").strip() or None
        last_asst = str(raw.get("last_assistant_message") or "").strip() or None
        transcript_path = str(raw.get("transcript_path") or "").strip() or None
        return TurnEndEvent(
            host=self.host_name,
            session_id=sid,
            conversation_id=self._conv_id(sid),
            turn_id=tid,
            user_input=prompt,
            assistant_output=last_asst,
            artifact_dir=None,
            transcript_path=transcript_path,
            should_skip=stop_active,
        )

    def parse_session_end(self, raw: dict[str, Any]) -> SessionEndEvent:
        sid = str(raw.get("session_id") or "").strip() or None
        reason = str(raw.get("reason") or "").strip()
        return SessionEndEvent(
            host=self.host_name,
            session_id=sid,
            conversation_id=self._conv_id(sid),
            reason=reason,
        )

    def render_session_start(self, result: SessionStartResult) -> dict[str, Any]:
        if result.context_text.strip():
            return {
                "hookSpecificOutput": {
                    "hookEventName": "SessionStart",
                    "additionalContext": result.context_text,
                }
            }
        return {}

    def render_turn_start(self, result: TurnStartResult) -> dict[str, Any]:
        if result.context_text.strip():
            return {
                "hookSpecificOutput": {
                    "hookEventName": "UserPromptSubmit",
                    "additionalContext": result.context_text,
                }
            }
        return {}

    def render_turn_end(self, result: TurnEndResult) -> dict[str, Any]:
        # Stop 为决策型协议，旁路观测不阻断，严格返回空对象（绝不混用 additionalContext）
        return {}

    def render_session_end(self, result: SessionEndResult) -> dict[str, Any]:
        return {}


class ClaudeCodeAdapter(CodexAdapter):
    """Anthropic Claude Code Hook 协议适配器（与 Codex 同源标准 JSON 协议，使用 claude: 会话前缀隔离）。"""

    host_name = "claude-code"
    session_prefix = "claude"


def get_adapter(host: str) -> AntigravityAdapter | CodexAdapter:
    if host == "claude-code":
        return ClaudeCodeAdapter()
    if host == "codex":
        return CodexAdapter()
    return AntigravityAdapter()


# ── 唯一生命周期编排器 ──


class LifecycleOrchestrator:
    """宿主无关的生命周期编排器。"""

    def __init__(self, *, spawn_background: bool = True) -> None:
        self.spawn_background = spawn_background

    def _spawn_dreamer(self, lock_owner: str, conv_id: str | None) -> None:
        if not self.spawn_background:
            return
        spawn_args = ["--lock-owner", lock_owner]
        if conv_id:
            spawn_args.extend(["--conversation-id", conv_id])
        spawn_background_module("anima_core.dreamer", spawn_args, cwd=Path.cwd())

    def _spawn_distiller_drain(self) -> None:
        if not self.spawn_background:
            return
        spawn_background_module("anima_core.distiller", ["--drain"], cwd=Path.cwd())

    def handle_session_start(self, event: SessionStartEvent, engine: AnimaEngine) -> SessionStartResult:
        conv_id = event.conversation_id
        text = engine.build_session_start_context(
            conversation_id=conv_id,
            source=event.source,
        )

        # 僵尸蒸馏任务回收；若有到期重试任务，异步拉起一次 drain
        engine.storage.recover_stale_distill_jobs()
        has_due_distill = engine.storage.has_due_distill_jobs()

        # compact 绝不当作新会话，不触发 Dreamer
        dream_lock_owner: str | None = None
        if event.source != "compact":
            dream_lock_owner = engine.claim_dream_lock_if_ready(conversation_id=conv_id)

        if dream_lock_owner:
            self._spawn_dreamer(dream_lock_owner, conv_id)
        if has_due_distill:
            self._spawn_distiller_drain()

        return SessionStartResult(context_text=text)

    def handle_turn_start(self, event: TurnStartEvent, engine: AnimaEngine) -> TurnStartResult:
        if event.should_skip or not event.user_input.strip():
            return TurnStartResult(context_text="")

        conv_id = event.conversation_id
        if event.host == "antigravity" and event.artifact_dir:
            turn_index = _bump_artifact_turn_index(event.artifact_dir, conv_id or "default")
            is_first_turn = turn_index == 0
        else:
            prev_sess = engine.storage.get_session_state(conv_id) if conv_id else None
            turn_index, _ = engine.storage.record_hook_turn_start(
                event.session_id or conv_id or "default",
                event.turn_id,
                event.user_input,
                host=event.host,
            )
            # Codex 已在 SessionStart 注入开局上下文，仅当从未经历过会话记录且 turn_index==0 时兜底
            is_first_turn = (
                (prev_sess is None or prev_sess.turn_count == 0)
                if event.host == "antigravity"
                else (prev_sess is None and turn_index == 0)
            )

        query_text, switch_notice = _maybe_switch_mode_from_input(
            engine,
            event.user_input,
            conversation_id=conv_id,
            allow_escaped_hash=event.host == "codex",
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
        return TurnStartResult(context_text=context_text)

    def handle_turn_end(self, event: TurnEndEvent, engine: AnimaEngine) -> TurnEndResult:
        if event.should_skip:
            return TurnEndResult(captured=False, distill_queued=False)

        conv_id = event.conversation_id
        sid = event.session_id or conv_id or "default"

        # 1. 解析用户输入与助手回复（严格优先级：hook_turns 缓存 -> 事件原生字段 -> transcript 辅助恢复）
        user_input = ""
        prompt_source = "stop_event"
        assistant_out = event.assistant_output

        if event.host in ("codex", "claude-code"):
            cached_turn = (
                engine.storage.get_hook_turn(sid, event.turn_id)
                if event.turn_id
                else engine.storage.get_latest_pending_hook_turn(sid)
            )
            if cached_turn and str(cached_turn.get("user_prompt") or "").strip():
                user_input = str(cached_turn["user_prompt"]).strip()
                prompt_source = "hook_cache"
            elif event.user_input:
                user_input = event.user_input.strip()
                prompt_source = "stop_event"

            if (not user_input or not assistant_out) and event.transcript_path:
                fb_user, fb_asst = extract_latest_messages_from_transcript_file(
                    event.transcript_path, host=event.host, turn_id=event.turn_id
                )
                if not user_input and fb_user:
                    user_input = fb_user
                    prompt_source = "transcript_fallback"
                if not assistant_out and fb_asst:
                    assistant_out = fb_asst
        else:
            user_input = (event.user_input or "").strip()
            prompt_source = "stop_event"
            if not assistant_out and event.artifact_dir:
                assistant_out = extract_latest_assistant_from_transcript(event.artifact_dir)

        if not user_input:
            return TurnEndResult(captured=False, distill_queued=False)

        # 2. 原子幂等捕获 Turn（Codex / Claude Code 按 (session_id, turn_id) 防重复处理）
        captured_turn_id = event.turn_id
        if event.host in ("codex", "claude-code"):
            captured_row = engine.storage.capture_hook_turn_end(
                sid,
                event.turn_id,
                user_prompt=user_input,
                assistant_output=assistant_out,
                prompt_source=prompt_source,
                host=event.host,
            )
            if captured_row is None:
                return TurnEndResult(captured=False, distill_queued=False)
            captured_turn_id = str(captured_row["turn_id"])

        # 3. 情绪感知 + 判断是否入队后台蒸馏
        d_mode = (engine.config.distill_mode or "auto").strip().lower()
        is_host_mode = d_mode in ("host", "agent")
        can_async = engine.config.auto_capture_memories and d_mode != "off" and not is_host_mode
        use_async_distill = False
        if can_async:
            if should_distill_turn(user_input):
                use_async_distill = True
            elif is_short_confirmation(user_input):
                use_async_distill = should_distill_turn(user_input, assistant_out)

        engine.process_turn_end(
            user_input,
            assistant_output=assistant_out,
            conversation_id=conv_id,
            run_auto_capture=(not use_async_distill and not is_host_mode),
        )

        # 4. 持久化蒸馏任务（Turn 落库成功与蒸馏完成完全解耦）
        distill_queued = False
        if use_async_distill:
            job_id = engine.storage.enqueue_distill_job(
                sid,
                captured_turn_id or "",
                conversation_id=conv_id,
                user_prompt=user_input,
                assistant_output=assistant_out,
            )
            if job_id is not None:
                distill_queued = True
                self._spawn_distiller_drain()

        # Antigravity 历史习惯保留 Stop 后检查 Dreamer；Codex Dreamer 严格由 SessionStart 触发
        if event.host == "antigravity":
            dream_lock_owner = engine.claim_dream_lock_if_ready(conversation_id=conv_id)
            if dream_lock_owner:
                self._spawn_dreamer(dream_lock_owner, conv_id)

        return TurnEndResult(captured=True, distill_queued=distill_queued)

    def handle_session_end(self, event: SessionEndEvent, engine: AnimaEngine) -> SessionEndResult:
        # 严格仅做结束记录与过期 TTL 清理，不删当前已处理记录，不启动 Dreamer
        sid = event.session_id or event.conversation_id or ""
        engine.storage.mark_session_ended(sid, reason=event.reason)
        return SessionEndResult(recorded=bool(sid))


# ── 统一 CLI / Hook 入口 ──


def run_hook_stage(
    stage: str,
    *,
    host: str = "auto",
    stdin_stream: TextIO | None = None,
    stdout_stream: TextIO | None = None,
    engine: AnimaEngine | None = None,
    spawn_background: bool = True,
) -> dict[str, Any]:
    """执行单个生命周期 Hook 阶段并将适配后的 JSON 写入 stdout。"""
    in_s = stdin_stream if stdin_stream is not None else sys.stdin
    out_s = stdout_stream if stdout_stream is not None else sys.stdout
    if hasattr(in_s, "reconfigure"):
        in_s.reconfigure(encoding="utf-8")
    if hasattr(out_s, "reconfigure"):
        out_s.reconfigure(encoding="utf-8")

    payload: dict[str, Any] = {}
    try:
        raw_text = in_s.read().strip()
        raw_event = json.loads(raw_text) if raw_text else {}
        if not isinstance(raw_event, dict):
            raw_event = {}

        resolved_host = detect_host(raw_event, host=host)
        adapter = get_adapter(resolved_host)
        orchestrator = LifecycleOrchestrator(spawn_background=spawn_background)

        own_engine = engine is None
        eng = engine if engine is not None else AnimaEngine()
        try:
            norm_stage = stage.strip().lower()
            if norm_stage == "session-start":
                ev = adapter.parse_session_start(raw_event)
                res = orchestrator.handle_session_start(ev, eng)
                payload = adapter.render_session_start(res)
            elif norm_stage in ("pre-invocation", "user-prompt-submit"):
                ev = adapter.parse_turn_start(raw_event)
                res = orchestrator.handle_turn_start(ev, eng)
                payload = adapter.render_turn_start(res)
            elif norm_stage == "stop":
                ev = adapter.parse_turn_end(raw_event)
                res = orchestrator.handle_turn_end(ev, eng)
                payload = adapter.render_turn_end(res)
            elif norm_stage == "session-end":
                ev = adapter.parse_session_end(raw_event)
                res = orchestrator.handle_session_end(ev, eng)
                payload = adapter.render_session_end(res)
        finally:
            if own_engine:
                eng.close()
    except Exception as exc:
        sys.stderr.write(f"[anima-hook:{stage}] {exc}\n")
        payload = {}

    out_s.write(json.dumps(payload, ensure_ascii=False))
    return payload
