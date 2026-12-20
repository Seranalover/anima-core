"""异步轻量 LLM 记忆蒸馏器：本地门控 + 三档端点自适应 + ADD/UPDATE/NOOP 决策。"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .config import AnimaConfig

logger = logging.getLogger(__name__)

_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_PURE_FILLER_RE = re.compile(
    r"^(?:好的|好|行|嗯|哦|收到|谢谢|感谢|明白|知道了|没问题|可以|继续|开始吧|"
    r"哈哈+|呵呵+|嘿嘿+|ok|okay|yes|no|sure|thanks|thx|got it)[!！。.~～\s]*$",
    re.IGNORECASE,
)
_SHORT_CONFIRM_RE = re.compile(
    r"^(?:(?:好|好的|行|嗯|可以)[,，\s]*)?(?:同意|赞同|可以|行|没问题|就这么办|就这么定|就按你说的办|按你说的办|按你说的来|按这个来|照这个做|就用这个|确认|批准|好的|好呀|ok|okay|yes|sure|agreed|sounds good)[!！。.~～\s]*$",
    re.IGNORECASE,
)
_EMBEDDING_MODEL_HINT_RE = re.compile(r"(?:embed|bge|nomic|mxbai|rerank|minilm)", re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

DEFAULT_LOCAL_PROBES: tuple[tuple[str, str], ...] = (
    ("ollama", "http://127.0.0.1:11434"),
    ("lm_studio", "http://127.0.0.1:1234"),
)


@dataclass(frozen=True)
class DistillEndpoint:
    base_url: str
    model: str
    api_key: str = ""
    provider: str = "openai_compatible"


@dataclass(frozen=True)
class DistillAction:
    action: str  # ADD | UPDATE | NOOP
    text: str = ""
    scope: str = "shared_user"
    channel: str | None = None
    target_id: str | None = None
    epistemic_type: str = "stated"
    attribution: str = "user"  # user | agreement | assistant_only
    quote: str = ""
    importance: float = 0.65
    ttl_days: float | None = None


_QUOTE_NORM_RE = re.compile(r"[\s，,。！？!?.：:；;\"'“”‘’`~～、()（）\[\]【】]+")


def verify_quote_in_source(
    quote: str,
    user_input: str,
    assistant_output: str | None = None,
) -> tuple[str | None, str | None]:
    """核验蒸馏器给出的 quote 是否真实出自本轮原文，返回 (原文片段, 'user'|'assistant')。"""
    q = (quote or "").strip()
    if len(q) < 4:
        return None, None
    norm_q = _QUOTE_NORM_RE.sub("", q).lower()
    if len(norm_q) < 4:
        return None, None

    for origin, src in (("user", user_input or ""), ("assistant", assistant_output or "")):
        if not src:
            continue
        if q in src:
            return q, origin
        norm_src = _QUOTE_NORM_RE.sub("", src).lower()
        if norm_q in norm_src:
            return q, origin
    return None, None


LLMCaller = Callable[[DistillEndpoint, str, str, float], str]


def strip_noise_for_gate(text: str) -> str:
    """剥离代码块与长引用，保留自然语言主体。"""
    cleaned = _CODE_BLOCK_RE.sub(" ", text or "")
    lines = [ln.strip() for ln in cleaned.splitlines() if not ln.lstrip().startswith(">")]
    return " ".join(ln for ln in lines if ln).strip()


def is_short_confirmation(user_input: str) -> bool:
    """判断用户输入是否为简短确认语（需结合上文助手提议才具记忆价值）。"""
    cleaned = strip_noise_for_gate((user_input or "").strip())
    if not cleaned or len(cleaned) > 16:
        return False
    return bool(_SHORT_CONFIRM_RE.match(cleaned))


def should_distill_turn(user_input: str, assistant_output: str | None = None) -> bool:
    """L0 免费门控：拦截空话、命令、纯代码粘贴与极短反问；若存在助手提议上下文，放行简短确认。"""
    raw = (user_input or "").strip()
    if not raw or raw.startswith(("/", "#")):
        return False
    cleaned = strip_noise_for_gate(raw)
    if (
        assistant_output
        and len(strip_noise_for_gate(assistant_output)) >= 20
        and is_short_confirmation(raw)
    ):
        return True
    if len(cleaned) < 8:
        return False
    if _PURE_FILLER_RE.match(cleaned):
        return False
    if len(cleaned) < 18 and cleaned.endswith(("?", "？")):
        return False
    return True


def _http_get_json(url: str, *, timeout: float) -> dict[str, Any] | None:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _pick_chat_model(names: list[str]) -> str | None:
    candidates = [n.strip() for n in names if n and not _EMBEDDING_MODEL_HINT_RE.search(n)]
    if not candidates:
        return None
    for preferred in ("qwen2.5:3b", "qwen2.5:7b", "qwen3:4b", "llama3.2", "gemma"):
        for item in candidates:
            if preferred in item.lower():
                return item
    return candidates[0]


def probe_local_endpoint(*, timeout: float = 0.25) -> DistillEndpoint | None:
    """快速探测本机 Ollama (11434) 或 LM Studio (1234) 可用推理服务。"""
    ollama_data = _http_get_json("http://127.0.0.1:11434/api/tags", timeout=timeout)
    if isinstance(ollama_data, dict):
        models = [str(m.get("name") or "") for m in ollama_data.get("models") or [] if isinstance(m, dict)]
        chosen = _pick_chat_model(models)
        if chosen:
            return DistillEndpoint(
                base_url="http://127.0.0.1:11434/v1",
                model=chosen,
                provider="ollama",
            )

    lms_data = _http_get_json("http://127.0.0.1:1234/v1/models", timeout=timeout)
    if isinstance(lms_data, dict):
        models = [str(m.get("id") or "") for m in lms_data.get("data") or [] if isinstance(m, dict)]
        chosen = _pick_chat_model(models)
        if chosen:
            return DistillEndpoint(
                base_url="http://127.0.0.1:1234/v1",
                model=chosen,
                provider="lm_studio",
            )
    return None


def resolve_distill_endpoint(
    config: AnimaConfig,
    *,
    local_probe: Callable[[], DistillEndpoint | None] | None = None,
) -> DistillEndpoint | None:
    """按 distill_mode (off | host | local | api | auto) 解析可用轻量 LLM 端点。"""
    mode = (config.distill_mode or "auto").strip().lower()
    if mode in ("off", "host", "agent"):
        return None

    base_url = (config.distill_base_url or "").strip().rstrip("/")
    model = (config.distill_model or "").strip()
    api_key = (config.distill_api_key or "").strip()

    if mode in ("api", "auto") and base_url and model:
        return DistillEndpoint(
            base_url=base_url,
            model=model,
            api_key=api_key,
            provider="configured",
        )
    if mode == "api":
        return None

    probe_fn = local_probe or probe_local_endpoint
    if mode in ("local", "auto"):
        if base_url and not model:
            data = _http_get_json(f"{base_url}/models", timeout=0.3)
            if isinstance(data, dict):
                names = [str(m.get("id") or "") for m in data.get("data") or [] if isinstance(m, dict)]
                chosen = _pick_chat_model(names)
                if chosen:
                    return DistillEndpoint(base_url=base_url, model=chosen, api_key=api_key, provider="local_custom")
        return probe_fn()
    return None


def call_openai_compatible(
    endpoint: DistillEndpoint,
    system_prompt: str,
    user_prompt: str,
    timeout: float = 15.0,
    *,
    max_tokens: int = 1024,
) -> str:
    """零第三方依赖调用 OpenAI-compatible /chat/completions 接口。"""
    url = f"{endpoint.base_url.rstrip('/')}/chat/completions"
    body = {
        "model": endpoint.model,
        "temperature": 0.1,
        "max_tokens": max(128, int(max_tokens)),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if endpoint.api_key:
        headers["Authorization"] = f"Bearer {endpoint.api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    choices = payload.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "").strip()


def build_distill_prompts(
    *,
    user_input: str,
    assistant_output: str | None,
    scenario: str,
    user_callname: str,
    existing_memories: list[dict[str, Any]],
) -> tuple[str, str]:
    """构造紧凑低 Token 消耗的记忆抽取与 ADD/UPDATE/NOOP 决策提示词。"""
    allowed_scopes = (
        "shared_work (工作/项目事实与协作约定) 或 shared_user (客观用户背景)"
        if scenario == "work"
        else f"shared_user (第三人称客观背景，用「他/用户」) 或 persona (涉及当前角色关系/称呼，用第一人称「我」+「{user_callname}」)"
    )
    system_prompt = (
        "你是记忆蒸馏器。只提取具备【长期或中期价值】的稳定事实、偏好或明确结论，最多 2 条；"
        "以下情况一律忽略（输出 {\"actions\":[]}）：(1) 闲聊/提问/当轮一次性指令或临时调试（如“先测一下 X”“帮我改下 Y”“临时跑一遍 Z”——除非用户明确声明“以后一直/每次都”，否则严禁升格成长期要求；最多给 ttl_days=1 或直接忽略）；"
        "(2) 仅助手单方建议而用户未明确确认；(3) 已被【已有记忆】覆盖（含 core 只读记忆）。\n"
        "质量铁律：text 必须脱离原对话也能独立理解（禁止“这个/那个/该方案”等悬空指代，必须补全对象名）；"
        "严禁过度推断（禁止把“考虑/打算/试试/先测一下”等临时念头或单次任务写成“长期偏好/明确要求”）；"
        "quote 必须原封不动逐字摘自本轮原文。\n"
        f"当前场景：{scenario}。允许 scope：{allowed_scopes}。\n"
        "严格输出合法 JSON：{\"actions\":[{\"action\":\"ADD|UPDATE|NOOP\",\"scope\":\"...\","
        "\"target_id\":\"仅UPDATE非core旧记忆时填写ID\",\"text\":\"完整独立的一句话事实(10-120字)\","
        "\"attribution\":\"user|agreement|assistant_only\","
        "\"epistemic_type\":\"stated|agreement|inference\",\"quote\":\"逐字原文片段\",\"importance\":0.65,\"ttl_days\":null}]}。"
    )

    existing_lines = "\n".join(
        f"- id={m['id']} | scope={m['scope']} | tier={m['tier']}{'(只读去重参考)' if m['tier'] == 'core' else ''} | {m['text']}"
        for m in existing_memories
    ) or "(无)"
    u_clip = strip_noise_for_gate(user_input)[:500]
    a_clip = strip_noise_for_gate(assistant_output or "")[:500]
    turn_block = f"用户: {u_clip}"
    if a_clip:
        turn_block += f"\n助手: {a_clip}"

    user_prompt = f"【已有相近记忆】\n{existing_lines}\n\n【本轮对话】\n{turn_block}"
    return system_prompt, user_prompt


def parse_json_payload(raw_text: str) -> Any:
    """容错解析 LLM 输出的 JSON（支持 markdown 代码块与外围文本剥离）。"""
    raw = (raw_text or "").strip()
    if not raw:
        return None
    fence = _JSON_FENCE_RE.search(raw)
    if fence:
        raw = fence.group(1).strip()

    try:
        return json.loads(raw)
    except Exception:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except Exception:
                return None
    return None


def parse_distill_actions(
    raw_text: str,
    *,
    allow_assistant_only: bool = False,
) -> list[DistillAction]:
    """容错解析轻量 LLM 返回的 JSON 决策列表。"""
    parsed = parse_json_payload(raw_text)
    if isinstance(parsed, dict):
        items = parsed.get("actions") or []
    elif isinstance(parsed, list):
        items = parsed
    else:
        return []

    actions: list[DistillAction] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        act = str(item.get("action") or "NOOP").strip().upper()
        if act not in ("ADD", "UPDATE"):
            continue
        raw_attr = item.get("attribution")
        ep_hint = str(item.get("epistemic_type") or "stated").strip().lower()
        if raw_attr is None or str(raw_attr).strip() == "":
            # 兼容未显式输出 attribution 的轻量模型，但仅允许 stated/agreement，禁止推断类冒充
            if ep_hint == "agreement":
                attribution = "agreement"
            elif ep_hint == "stated":
                attribution = "user"
            else:
                continue
        else:
            attribution = str(raw_attr).strip().lower()
            allowed_attrs = (
                ("user", "agreement", "assistant_only")
                if allow_assistant_only
                else ("user", "agreement")
            )
            if attribution not in allowed_attrs:
                continue
        text = str(item.get("text") or "").strip()
        if len(text) < 6 or len(text) > 200:
            continue
        scope = str(item.get("scope") or "shared_user").strip()
        if scope not in ("shared_user", "shared_work", "persona"):
            scope = "shared_user"
        ep = str(item.get("epistemic_type") or "stated").strip()
        if attribution == "agreement":
            ep = "agreement"
        elif ep not in ("stated", "agreement", "inference"):
            ep = "stated"
        target_id = str(item.get("target_id") or "").strip() or None
        if act == "UPDATE" and not target_id:
            act = "ADD"
        quote = str(item.get("quote") or "").strip()[:120]
        ttl_raw = item.get("ttl_days")
        ttl_days: float | None = None
        if ttl_raw is not None and ttl_raw != "":
            try:
                val = float(ttl_raw)
                if 0.5 <= val <= 365.0:
                    ttl_days = val
            except Exception:
                ttl_days = None
        try:
            imp = max(0.3, min(0.9, float(item.get("importance", 0.65))))
        except Exception:
            imp = 0.65
        actions.append(
            DistillAction(
                action=act,
                text=text,
                scope=scope,
                channel=str(item.get("channel")).strip() if item.get("channel") else None,
                target_id=target_id,
                epistemic_type=ep,
                attribution=attribution,
                quote=quote,
                importance=imp,
                ttl_days=ttl_days,
            )
        )
        if len(actions) >= 2:
            break
    return actions


def extract_latest_assistant_from_transcript(artifact_dir: str | None) -> str | None:
    """从 Antigravity 会话 transcript.jsonl 尾部安全提取最近一条助手回复（非阻塞只读）。"""
    if not artifact_dir:
        return None
    transcript = Path(artifact_dir) / ".system_generated" / "logs" / "transcript.jsonl"
    if not transcript.exists():
        return None
    try:
        # 仅读取文件尾部最多 128KB，避免大日志卡顿，同时覆盖工具调用较多的轮次
        size = transcript.stat().st_size
        with transcript.open("rb") as fh:
            if size > 131072:
                fh.seek(size - 131072)
            tail = fh.read().decode("utf-8", errors="ignore")
        for line in reversed(tail.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            role = str(obj.get("role") or obj.get("sender") or "").lower()
            source = str(obj.get("source") or "").lower()
            step_type = str(obj.get("type") or "").lower()
            is_agy_assistant = source == "model" and step_type in ("planner_response", "assistant_response", "response")
            is_generic_assistant = role in ("assistant", "model") and step_type not in ("generic", "tool", "tool_result")
            if not (is_agy_assistant or is_generic_assistant):
                continue
            content = obj.get("content") or obj.get("text") or obj.get("message") or ""
            if isinstance(content, list):
                parts = [str(p.get("text") or "") for p in content if isinstance(p, dict)]
                content = " ".join(parts)
            text = str(content).strip()
            if text:
                return text[:1200]
    except Exception:
        return None
    return None


def spawn_background_module(module_name: str, extra_args: list[str], *, cwd: Path) -> None:
    """跨平台非阻塞拉起后台 Python 模块子进程（供 Hooks 共用）。"""
    cmd = [sys.executable, "-m", module_name, *extra_args]
    kwargs: dict[str, Any] = {
        "cwd": str(cwd),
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


def drain_distill_jobs(
    engine: Any,
    *,
    job_id: str | None = None,
    max_jobs: int = 8,
    lease_seconds: float = 300.0,
) -> dict[str, int]:
    """消费 SQLite distill_jobs 持久化队列：先回收僵尸任务，再幂等执行并回写结果/重试计划。"""
    recovered = engine.storage.recover_stale_distill_jobs(lease_seconds=lease_seconds)
    processed = 0
    succeeded = 0
    failed = 0
    for _ in range(max(1, int(max_jobs))):
        job = engine.storage.claim_next_distill_job(job_id=job_id if processed == 0 else None)
        if job is None:
            break
        processed += 1
        jid = str(job["job_id"])
        try:
            engine.distill_turn_memories(
                user_input=str(job.get("user_prompt") or ""),
                assistant_output=job.get("assistant_output"),
                conversation_id=job.get("conversation_id"),
            )
            engine.storage.finish_distill_job(jid, ok=True)
            succeeded += 1
        except Exception as exc:
            logger.warning("Distill job %s failed: %s", jid, exc)
            engine.storage.finish_distill_job(jid, ok=False, error=str(exc))
            failed += 1
        if job_id:
            break
    return {
        "recovered": recovered,
        "processed": processed,
        "succeeded": succeeded,
        "failed": failed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Anima Core background memory distiller worker")
    parser.add_argument("--payload-file", default=None, help="Legacy path to temporary turn payload JSON")
    parser.add_argument("--drain", action="store_true", help="Drain queued SQLite distill_jobs")
    parser.add_argument("--job-id", default=None, help="Run a specific SQLite distill_job ID")
    parser.add_argument("--max-jobs", type=int, default=8, help="Max queued jobs per worker run")
    args = parser.parse_args()

    from .engine import AnimaEngine

    if args.drain or args.job_id:
        engine = AnimaEngine()
        try:
            drain_distill_jobs(engine, job_id=args.job_id, max_jobs=args.max_jobs)
        finally:
            engine.close()
        return

    if not args.payload_file:
        return

    payload_path = Path(args.payload_file)
    try:
        data = json.loads(payload_path.read_text(encoding="utf-8"))
        engine = AnimaEngine()
        try:
            engine.distill_turn_memories(
                user_input=str(data.get("user_input") or ""),
                assistant_output=data.get("assistant_output"),
                conversation_id=data.get("conversation_id"),
            )
        finally:
            engine.close()
    except Exception as exc:
        logger.warning("Background distiller failed: %s", exc)
    finally:
        try:
            payload_path.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()
