"""Sleep Cycle（梦境整理）调度门控、提示词构造与批处理计划解析。"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from .config import AnimaConfig
from .distiller import DistillEndpoint, parse_json_payload
from .storage import MemoryRecord

logger = logging.getLogger(__name__)

DREAM_LAST_AT_KEY = "dream_last_at"
DREAM_LOCK_AT_KEY = "dream_lock_at"
DREAM_PROPOSALS_KEY = "dream_proposals"
DREAM_LAST_REPORT_KEY = "dream_last_report"

DREAM_THOUGHT_TAG = "dream_thought"
DREAM_REFLECTION_TAG = "dream_reflection"

DREAM_COOLDOWN_SEC = 12 * 3600
DREAM_LOCK_TTL_SEC = 600
DREAM_BACKLOG_ELAPSED_SEC = 18 * 3600
DREAM_BACKLOG_MIN_EPISODIC = 6
DREAM_OVERNIGHT_IDLE_SEC = 8 * 3600
DREAM_OVERNIGHT_MIN_EPISODIC = 2


@dataclass(frozen=True)
class DreamReadiness:
    ready: bool
    reason: str
    new_episodic_count: int
    elapsed_hours: float | None
    idle_hours: float | None
    pending_proposals_count: int = 0
    locked: bool = False


@dataclass(frozen=True)
class DreamBeliefItem:
    scope: str
    text: str
    derived_from: list[str] = field(default_factory=list)
    supersede_ids: list[str] = field(default_factory=list)
    importance: float = 0.78


@dataclass(frozen=True)
class DreamProposalItem:
    kind: str  # update_core | update_persona | add_work_protocol | style_adjust
    scope: str
    proposed_text: str
    reason: str
    target_id: str | None = None
    old_text: str = ""
    evidence_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DreamThoughtItem:
    scope: str
    text: str
    ttl_days: float = 3.0


@dataclass(frozen=True)
class DreamPlan:
    beliefs: list[DreamBeliefItem] = field(default_factory=list)
    proposals: list[DreamProposalItem] = field(default_factory=list)
    thoughts: list[DreamThoughtItem] = field(default_factory=list)
    reflection_title: str = ""
    reflection_content: str = ""
    style_note: str = ""


def resolve_dream_endpoint(config: AnimaConfig) -> DistillEndpoint | None:
    """梦境整理仅允许云端 API（如 DeepSeek）或宿主模型(host)；拒绝回落到 4B 本地小模型。"""
    mode = (config.distill_mode or "auto").strip().lower()
    if mode not in ("auto", "api"):
        return None
    base_url = (config.distill_base_url or "").strip().rstrip("/")
    model = (config.distill_model or "").strip()
    api_key = (config.distill_api_key or "").strip()
    if not (base_url and model and api_key):
        return None
    return DistillEndpoint(
        base_url=base_url,
        model=model,
        api_key=api_key,
        provider="dream_api",
    )


def parse_dream_lock(raw_lock: Any) -> tuple[float | None, str | None]:
    """兼容旧浮点时间戳与新版 {ts, owner} 互斥锁结构。"""
    if isinstance(raw_lock, dict):
        ts = raw_lock.get("ts")
        owner = raw_lock.get("owner")
        return (float(ts) if isinstance(ts, (int, float)) else None, str(owner) if owner else None)
    if isinstance(raw_lock, (int, float)):
        return float(raw_lock), None
    return None, None


def evaluate_dream_readiness(
    *,
    unprocessed_episodic: list[MemoryRecord],
    last_dream_at: float | None,
    last_activity_at: float | None,
    lock_at: Any,
    lock_owner: str | None = None,
    pending_proposals_count: int = 0,
    now_ts: float | None = None,
) -> DreamReadiness:
    """
    判定当前是否达到 Sleep Cycle 触发门槛：
    1. 600s 并发防抖锁 + 12h 全局冷却锁（若 lock_owner 与持锁者匹配则放行）；
    2. 积压触发：距上次做梦 >= 18h（或从未做梦）且新增未整理 episodic >= 6 条；
    3. 跨夜触发：距上次对话活跃 >= 8h 且新增未整理 episodic >= 2 条。
    """
    now = float(now_ts) if now_ts is not None else time.time()
    count = len(unprocessed_episodic)
    elapsed_sec = (now - float(last_dream_at)) if last_dream_at is not None else None
    idle_sec = (now - float(last_activity_at)) if last_activity_at is not None else None
    elapsed_h = round(elapsed_sec / 3600.0, 2) if elapsed_sec is not None else None
    idle_h = round(idle_sec / 3600.0, 2) if idle_sec is not None else None

    lock_ts, current_owner = parse_dream_lock(lock_at)
    is_own_lock = bool(lock_owner and current_owner and lock_owner == current_owner)
    if lock_ts is not None and not is_own_lock and (now - lock_ts) < DREAM_LOCK_TTL_SEC:
        return DreamReadiness(
            ready=False,
            reason="locked",
            new_episodic_count=count,
            elapsed_hours=elapsed_h,
            idle_hours=idle_h,
            pending_proposals_count=pending_proposals_count,
            locked=True,
        )

    if elapsed_sec is not None and elapsed_sec < DREAM_COOLDOWN_SEC:
        return DreamReadiness(
            ready=False,
            reason="cooldown",
            new_episodic_count=count,
            elapsed_hours=elapsed_h,
            idle_hours=idle_h,
            pending_proposals_count=pending_proposals_count,
        )

    if count >= DREAM_BACKLOG_MIN_EPISODIC and (elapsed_sec is None or elapsed_sec >= DREAM_BACKLOG_ELAPSED_SEC):
        return DreamReadiness(
            ready=True,
            reason="backlog",
            new_episodic_count=count,
            elapsed_hours=elapsed_h,
            idle_hours=idle_h,
            pending_proposals_count=pending_proposals_count,
        )

    if count >= DREAM_OVERNIGHT_MIN_EPISODIC and idle_sec is not None and idle_sec >= DREAM_OVERNIGHT_IDLE_SEC:
        return DreamReadiness(
            ready=True,
            reason="overnight",
            new_episodic_count=count,
            elapsed_hours=elapsed_h,
            idle_hours=idle_h,
            pending_proposals_count=pending_proposals_count,
        )

    return DreamReadiness(
        ready=False,
        reason="below_threshold",
        new_episodic_count=count,
        elapsed_hours=elapsed_h,
        idle_hours=idle_h,
        pending_proposals_count=pending_proposals_count,
    )


def build_dream_prompts(
    *,
    scenario: str,
    persona_id: str,
    user_callname: str,
    episodic_items: list[dict[str, Any]],
    existing_anchors: list[dict[str, Any]],
    recent_diaries: list[dict[str, Any]],
    style_rules: list[str],
) -> tuple[str, str]:
    """构造 Sleep Cycle 批处理提示词（整合认知、提案待审、留念头、复盘日记）。"""
    role_hint = (
        f"当前激活人设：{persona_id}，对方称呼：{user_callname}（persona 记忆用第一人称「我」+「{user_callname}」，shared_user/shared_work 用第三人称）。"
        if persona_id and persona_id != "none"
        else "当前为无特定人设工作态（shared_work / shared_user 用第三人称客观描述）。"
    )
    system_prompt = (
        "你是 Anima Core 的夜间梦境整理器（Sleep Cycle）。请批量回顾近期积累的 episodic 记忆碎片与日记，输出结构化整理方案。\n"
        f"{role_hint}\n"
        "安全红线（严格遵守）：\n"
        "1. 绝对禁止直接修改/覆写 tier=core 的记忆！凡涉及修改 core、推翻既有稳定认知、大改人设偏好或新增 work_protocol 规范，必须放进 proposals 待用户拍板，禁止放进 beliefs。\n"
        "2. beliefs 只用于归纳【待整理 episodic 碎片】产生的新认知或跨碎片结论：严禁把【已有核心与长期记忆参考】的原内容直接复读、拼盘或抄写进新的 beliefs；凡是被某条 belief 吸收消化掉的【待整理 episodic 碎片】，务必将其 ID 全部填入 supersede_ids 完成归档去重（derived_from 必填源 ID；supersede_ids 仅可填非 core 碎片 ID）。\n"
        "3. thoughts 最多 2 条，写“下次见面想接着聊的话题/还没收尾的思路/突然想到的点子”，简短自然（15-80字），避免客服腔。\n"
        "4. reflection_diary 用简洁自然的复盘口吻回顾本阶段互动，包含一条 style_note（自省有没有啰嗦、迎合或掉回套话）。\n"
        "严格输出合法 JSON（无多余解释）：\n"
        "{\"beliefs\":[{\"scope\":\"shared_user|shared_work|persona\",\"text\":\"...\",\"derived_from\":[\"mem_...\"],\"supersede_ids\":[\"mem_...\"],\"importance\":0.78}],"
        "\"proposals\":[{\"kind\":\"update_core|update_persona|add_work_protocol|style_adjust\",\"scope\":\"shared_user|shared_work|persona\",\"target_id\":\"可选旧ID\",\"old_text\":\"可选\",\"proposed_text\":\"...\",\"reason\":\"...\",\"evidence_ids\":[\"mem_...\"]}],"
        "\"thoughts\":[{\"scope\":\"persona|shared_work|shared_user\",\"text\":\"...\",\"ttl_days\":3}],"
        "\"reflection_diary\":{\"title\":\"夜间梦境复盘\",\"content\":\"...\",\"style_note\":\"...\"}}"
    )

    ep_lines = "\n".join(
        f"- id={m['id']} | scope={m['scope']} | ep={m['epistemic_type']} | {m['text']}"
        for m in episodic_items
    ) or "(无新增碎片)"

    anchor_lines = "\n".join(
        f"- id={m['id']} | tier={m['tier']}{'(只读保护)' if m['tier'] == 'core' else ''} | scope={m['scope']} | {m['text']}"
        for m in existing_anchors
    ) or "(无)"

    diary_lines = "\n".join(
        f"- [{d.get('entry_date')}] {d.get('title')}: {str(d.get('content') or '')[:180]}"
        for d in recent_diaries
    ) or "(无)"

    style_lines = "\n".join(f"- {r}" for r in style_rules[:8]) or "(无)"

    user_prompt = (
        f"当前场景：{scenario}\n\n"
        f"【待整理 episodic 碎片（{len(episodic_items)} 条）】\n{ep_lines}\n\n"
        f"【已有核心与长期记忆参考】\n{anchor_lines}\n\n"
        f"【近期日记摘要】\n{diary_lines}\n\n"
        f"【当前风格约定】\n{style_lines}"
    )
    return system_prompt, user_prompt


def parse_dream_plan(raw_or_dict: str | dict[str, Any]) -> DreamPlan:
    """容错解析 Sleep Cycle 产出的 JSON 整理方案。"""
    parsed = raw_or_dict if isinstance(raw_or_dict, dict) else parse_json_payload(str(raw_or_dict or ""))
    if not isinstance(parsed, dict):
        return DreamPlan()

    beliefs: list[DreamBeliefItem] = []
    for item in parsed.get("beliefs") or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if len(text) < 6 or len(text) > 260:
            continue
        scope = str(item.get("scope") or "shared_user").strip()
        if scope not in ("shared_user", "shared_work", "persona"):
            scope = "shared_user"
        derived = [str(x).strip() for x in (item.get("derived_from") or []) if str(x).strip()]
        superseded = [str(x).strip() for x in (item.get("supersede_ids") or []) if str(x).strip()]
        try:
            imp = max(0.5, min(0.92, float(item.get("importance", 0.78))))
        except Exception:
            imp = 0.78
        beliefs.append(
            DreamBeliefItem(
                scope=scope,
                text=text,
                derived_from=derived[:8],
                supersede_ids=superseded[:8],
                importance=imp,
            )
        )
        if len(beliefs) >= 6:
            break

    proposals: list[DreamProposalItem] = []
    for item in parsed.get("proposals") or []:
        if not isinstance(item, dict):
            continue
        proposed_text = str(item.get("proposed_text") or item.get("text") or "").strip()
        reason = str(item.get("reason") or "").strip()
        if len(proposed_text) < 4 or not reason:
            continue
        kind = str(item.get("kind") or "update_persona").strip()
        if kind not in ("update_core", "update_persona", "add_work_protocol", "style_adjust"):
            kind = "update_persona"
        scope = str(item.get("scope") or "persona").strip()
        if scope not in ("shared_user", "shared_work", "persona"):
            scope = "persona"
        target_id = str(item.get("target_id") or "").strip() or None
        old_text = str(item.get("old_text") or "").strip()[:240]
        ev_ids = [str(x).strip() for x in (item.get("evidence_ids") or []) if str(x).strip()]
        proposals.append(
            DreamProposalItem(
                kind=kind,
                scope=scope,
                proposed_text=proposed_text[:260],
                reason=reason[:260],
                target_id=target_id,
                old_text=old_text,
                evidence_ids=ev_ids[:8],
            )
        )
        if len(proposals) >= 5:
            break

    thoughts: list[DreamThoughtItem] = []
    for item in parsed.get("thoughts") or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if len(text) < 6 or len(text) > 160:
            continue
        scope = str(item.get("scope") or "persona").strip()
        if scope not in ("shared_user", "shared_work", "persona"):
            scope = "persona"
        try:
            ttl = max(1.0, min(7.0, float(item.get("ttl_days", 3.0))))
        except Exception:
            ttl = 3.0
        thoughts.append(DreamThoughtItem(scope=scope, text=text, ttl_days=ttl))
        if len(thoughts) >= 2:
            break

    refl = parsed.get("reflection_diary") if isinstance(parsed.get("reflection_diary"), dict) else {}
    refl_title = str(refl.get("title") or "夜间梦境复盘").strip()[:60]
    refl_content = str(refl.get("content") or "").strip()[:1000]
    style_note = str(refl.get("style_note") or "").strip()[:240]

    return DreamPlan(
        beliefs=beliefs,
        proposals=proposals,
        thoughts=thoughts,
        reflection_title=refl_title,
        reflection_content=refl_content,
        style_note=style_note,
    )


def main() -> None:
    """内部后台异步 worker（仅由 SessionStart/Stop Hook 在满足门控时非阻塞拉起）。"""
    parser = argparse.ArgumentParser(description="Anima Core background Sleep Cycle worker")
    parser.add_argument("--conversation-id", default=None, help="Optional originating conversation ID")
    parser.add_argument("--lock-owner", default=None, help="Pre-claimed lock owner token from hook")
    args = parser.parse_args()

    try:
        from .engine import AnimaEngine

        engine = AnimaEngine()
        try:
            engine.run_dream_cycle(
                conversation_id=args.conversation_id or None,
                force=False,
                lock_owner=args.lock_owner or None,
            )
        finally:
            engine.close()
    except Exception as exc:
        logger.warning("Background sleep cycle failed: %s", exc)


if __name__ == "__main__":
    main()
