"""AnimaEngine 统一门面：协调存储、检索、多维情感与场景人设。"""

from __future__ import annotations

import re
import shutil
import time
from pathlib import Path
from typing import Any

from .affect import AffectEngine, AffectSnapshot
from .config import AnimaConfig
from .diary import DiaryManager
from .embeddings import LocalOnnxEmbedder
from .persona import PersonaManager
from .retrieval import ScoredMemory, hybrid_recall
from .storage import (
    VALID_CHANNELS,
    VALID_SCENARIOS,
    VALID_SCOPES,
    VALID_TIERS,
    AnimaStorage,
    DiaryRecord,
    MemoryRecord,
    PersonaProfile,
)
from .tokenizer import jaccard_similarity

# 场景默认注入哪些作用域的记忆：
# - work + none: 仅 shared_work + shared_user
# - work + 激活人设: 同一个人在上班，可检索工作/个人与彼此之间的工作沟通约定
# - daily: persona + shared_user
# - rp: 严格仅 persona
SCENARIO_SCOPES: dict[str, list[str]] = {
    "work": ["shared_work", "shared_user", "persona"],
    "daily": ["persona", "shared_user"],
    "rp": ["persona"],
}

_SHARED_RELATIONAL_GUARD_RE = re.compile(
    r"我们|跟我|让我|对我|把我|给我|要我|问我|和我|陪我|嫌我|试我|离开我|喜欢我|爱我|哄我|逗我|现在的我|这样的我|是我自己|我自己"
)

_WORK_CAPTURE_RE = re.compile(
    r"(?:以后|今后|默认|项目|仓库|代码|这里).{0,12}(?:都用|使用|采用|统一|改成|禁止|不要)"
)
_USER_CAPTURE_RE = re.compile(
    r"^(?:我喜欢|我不喜欢|我讨厌|我平时|我习惯|我住在|我在学|我养了|我每天|记住)"
)
_SENTENCE_SPLIT_RE = re.compile(r"[^。！？!\n]+[。！？!\n]*")
_QUESTION_HINT_RE = re.compile(
    r"[？?]|^(?:要不要|能不能|是不是|有没有|可不可以|怎么|为何|为什么|哪里|哪个|谁|什么|几)|(?:吗|呢|吧)$"
)


class AnimaEngine:
    """Anima Core 主引擎。"""

    def __init__(self, config: AnimaConfig | None = None) -> None:
        self.config = config or AnimaConfig.load()
        self.config.ensure_dirs()
        assert self.config.db_path is not None
        self.storage = AnimaStorage(self.config.db_path)
        self.embedder = LocalOnnxEmbedder(self.config)
        self.affect = AffectEngine(self.storage)
        self.personas = PersonaManager(self.storage)
        self.diaries = DiaryManager(self.storage, self.config.data_dir / "diaries")

    def close(self) -> None:
        self.storage.close()

    # ---------- 记忆读写与检索 ----------

    def remember(
        self,
        text: str,
        *,
        scope: str = "shared_user",
        persona_id: str | None = None,
        tier: str = "long_term",
        channel: str | None = None,
        conversation_id: str | None = None,
        tags: list[str] | None = None,
        importance: float = 0.65,
        emotion_tag: str | None = None,
        source: str = "agent",
        supersede_id: str | None = None,
        ttl_days: float | None = None,
        skip_duplicate_check: bool = False,
        compute_embedding: bool = True,
        allow_relational: bool = False,
    ) -> tuple[MemoryRecord, str]:
        """
        写入一条记忆。
        返回 (record, status)，status 为 'created' | 'duplicate' | 'superseded'。
        """
        clean = text.strip()
        if not clean:
            raise ValueError("Memory text cannot be empty")
        if scope not in VALID_SCOPES:
            raise ValueError(f"Invalid scope '{scope}', expected {sorted(VALID_SCOPES)}")
        if tier not in VALID_TIERS:
            raise ValueError(f"Invalid tier '{tier}', expected {sorted(VALID_TIERS)}")

        if channel is not None:
            if channel not in VALID_CHANNELS:
                raise ValueError(f"Invalid channel '{channel}', expected {sorted(VALID_CHANNELS)}")
            resolved_channel = channel
        elif scope == "shared_work":
            resolved_channel = "work_protocol"
        elif scope == "persona":
            # 存量与新建 persona 记忆默认保守归入非工作通道，显式声明 work_protocol 才进入工作态
            resolved_channel = "private_relation"
        else:
            resolved_channel = "default"

        active_pid = persona_id or self.personas.get_active_persona_id(
            self.config.default_persona, conversation_id=conversation_id
        )
        if scope == "persona" and (not active_pid or active_pid == "none"):
            raise ValueError("scope='persona' 需要指定有效 persona_id（或先激活非 none 人设）")
        if (
            not allow_relational
            and scope in ("shared_user", "shared_work")
            and _SHARED_RELATIONAL_GUARD_RE.search(clean)
        ):
            raise ValueError(
                f"检测到第一人称或角色关系表述，禁止写入 {scope} 以防跨角色串台；请改用 scope='persona' 绑定当前角色。"
            )

        if not skip_duplicate_check and not supersede_id:
            existing = self.storage.list_memories(
                scopes=[scope],
                persona_id=active_pid if scope == "persona" else None,
                channels=[resolved_channel],
                limit=300,
            )
            for item in existing:
                if item.text == clean or jaccard_similarity(item.text, clean) >= 0.78:
                    return item, "duplicate"

        emb = self.embedder.encode_one(clean, is_query=False) if compute_embedding else None
        expires_at = (time.time() + ttl_days * 86400.0) if ttl_days and ttl_days > 0 else None

        with self.storage.transaction():
            rec = self.storage.insert_memory(
                text=clean,
                scope=scope,
                persona_id=active_pid if scope == "persona" else None,
                tier=tier,
                channel=resolved_channel,
                tags=tags,
                importance=importance,
                emotion_tag=emotion_tag,
                source=source,
                expires_at=expires_at,
                embedding=emb,
            )

            if supersede_id:
                self.storage.archive_memory(supersede_id, superseded_by=rec.id)
                return rec, "superseded"
            return rec, "created"

    def recall(
        self,
        query: str,
        *,
        scenario: str | None = None,
        persona_id: str | None = None,
        scopes: list[str] | None = None,
        channels: list[str] | None = None,
        conversation_id: str | None = None,
        limit: int | None = None,
        include_core: bool = True,
        mark_recalled: bool = False,
    ) -> dict[str, Any]:
        """按当前场景、会话状态与通道硬隔离执行混合召回。"""
        sess_sc, sess_pid = self.personas.resolve_session_context(
            self.config.default_scenario,
            self.config.default_persona,
            conversation_id=conversation_id,
        )
        sc = scenario or sess_sc
        if sc not in VALID_SCENARIOS:
            sc = "work"
        pid = persona_id or sess_pid
        target_scopes = scopes or SCENARIO_SCOPES[sc]
        if pid == "none":
            target_scopes = [s for s in target_scopes if s != "persona"]

        if channels is not None:
            for ch in channels:
                if ch not in VALID_CHANNELS:
                    raise ValueError(f"Invalid channel '{ch}', expected {sorted(VALID_CHANNELS)}")

        if sc == "work":
            # work 模式硬过滤：无论 SessionStart core 还是 hybrid_recall，只放行 work_protocol
            effective_channels: list[str] | None = (
                ["work_protocol"]
                if channels is None
                else [c for c in channels if c == "work_protocol"]
            )
        else:
            effective_channels = channels

        candidates = self.storage.list_memories(
            scopes=target_scopes,
            persona_id=pid,
            channels=effective_channels,
            limit=800,
        )

        core_records: list[MemoryRecord] = []
        search_pool: list[MemoryRecord] = []
        for rec in candidates:
            if include_core and rec.tier == "core":
                core_records.append(rec)
            else:
                search_pool.append(rec)

        core_records.sort(key=lambda r: (r.importance, r.updated_at), reverse=True)
        core_selected = core_records[: self.config.core_limit]

        top_k = limit if limit is not None else self.config.recall_limit
        scope_weights = (
            {"shared_work": 1.25, "shared_user": 1.0, "persona": 0.90}
            if sc == "work"
            else None
        )
        hits: list[ScoredMemory] = hybrid_recall(
            query=query,
            candidates=search_pool,
            embedder=self.embedder,
            limit=top_k,
            scope_weights=scope_weights,
        )

        if mark_recalled:
            self.storage.mark_recalled([h.record.id for h in hits])

        return {
            "scenario": sc,
            "persona_id": pid,
            "conversation_id": (conversation_id or "").strip() or None,
            "scopes": target_scopes,
            "channels": effective_channels,
            "embedding_active": self.embedder.is_model_cached() and self.config.embedding_enabled,
            "core": core_selected,
            "hits": hits,
        }

    def backfill_embeddings(self, batch_size: int = 32) -> int:
        """为尚未生成向量的存量记忆补全本地 ONNX 向量。"""
        if not self.embedder.available:
            return 0
        all_mems = self.storage.list_memories(include_archived=False, limit=5000)
        missing = [m for m in all_mems if m.embedding is None]
        if not missing:
            return 0

        updated = 0
        for i in range(0, len(missing), batch_size):
            batch = missing[i : i + batch_size]
            vecs = self.embedder.encode([m.text for m in batch], is_query=False)
            if vecs is None or len(vecs) != len(batch):
                break
            for m, vec in zip(batch, vecs):
                self.storage.update_embedding(m.id, vec)
                updated += 1
        return updated

    # ---------- 场景 / 人设 / 情绪 ----------

    def switch_scenario(
        self,
        scenario: str,
        persona_id: str | None = None,
        *,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        cid = (conversation_id or "").strip()
        if cid:
            st = self.storage.upsert_session_state(
                cid,
                scenario=scenario,
                active_persona=persona_id,
                default_scenario=self.config.default_scenario,
                default_persona=self.config.default_persona,
            )
            return {
                "scenario": st.scenario,
                "persona_id": st.active_persona,
                "conversation_id": st.conversation_id,
            }
        with self.storage.transaction():
            sc = self.personas.set_active_scenario(scenario)
            if persona_id is not None:
                self.personas.set_active_persona_id(persona_id)
            pid = self.personas.get_active_persona_id(self.config.default_persona)
        return {"scenario": sc, "persona_id": pid}

    def backup_data(self, *, label: str = "manual", include_diaries: bool = True) -> dict[str, Any]:
        """创建 SQLite 一致性热备，并可选备份 diaries Markdown 目录。"""
        db_backup = self.storage.backup_to(label=label)
        diaries_backup: str | None = None
        diaries_root = self.config.data_dir / "diaries"
        if include_diaries and diaries_root.exists():
            md_files = list(diaries_root.rglob("*.md"))
            if md_files:
                dest_dir = db_backup.parent / f"{db_backup.stem}.diaries"
                shutil.copytree(diaries_root, dest_dir, dirs_exist_ok=True)
                diaries_backup = str(dest_dir)
        return {"ok": True, "db_backup": str(db_backup), "diaries_backup": diaries_backup}

    def restore_database(self, backup_path: str | Path) -> dict[str, Any]:
        """从经过完整性校验的备份文件恢复 SQLite 数据库。"""
        return self.storage.restore_from_backup(Path(backup_path))

    def archive_persona(self, persona_id: str) -> bool:
        return self.storage.archive_persona(persona_id)

    def restore_persona(self, persona_id: str) -> bool:
        return self.storage.restore_persona(persona_id)

    def delete_or_archive_persona(
        self,
        persona_id: str,
        *,
        hard_delete: bool = False,
        confirm_persona_id: str | None = None,
        purge_style_and_affect: bool = False,
    ) -> dict[str, Any]:
        """带安全保护的人设删除/归档：默认软归档，硬删除必须二次确认匹配 persona_id 且保留记忆与日记。"""
        pid = persona_id.strip()
        if not pid:
            raise ValueError("persona_id cannot be empty")
        counts = self.storage.persona_related_counts(pid)
        was_active = self.personas.get_active_persona_id(self.config.default_persona) == pid
        if not hard_delete:
            ok = self.storage.archive_persona(pid)
            return {
                "ok": ok,
                "mode": "archived",
                "persona_id": pid,
                "was_active": was_active,
                "preserved_counts": counts,
            }
        if confirm_persona_id != pid:
            raise ValueError(
                f"Hard delete requires confirm_persona_id == '{pid}' to prevent accidental deletion"
            )
        ok = self.storage.delete_persona(
            pid,
            confirm=True,
            purge_style_and_affect=purge_style_and_affect,
        )
        return {
            "ok": ok,
            "mode": "hard_deleted",
            "persona_id": pid,
            "was_active": was_active,
            "preserved_counts": counts,
        }

    def upsert_persona(
        self,
        *,
        persona_id: str,
        display_name: str,
        prompt_text: str,
        description: str = "",
        corpus: list[dict[str, str]] | None = None,
        affect_baseline: dict[str, float] | None = None,
    ) -> PersonaProfile:
        prof = PersonaProfile(
            persona_id=persona_id.strip(),
            display_name=display_name.strip(),
            description=description.strip(),
            prompt_text=prompt_text.strip(),
            corpus=corpus or [],
            affect_baseline=affect_baseline or {},
        )
        self.storage.upsert_persona(prof)
        return prof

    def update_affect(
        self,
        deltas: dict[str, float],
        *,
        persona_id: str | None = None,
        conversation_id: str | None = None,
        affection_delta: float = 0.0,
        guard_delta: float = 0.0,
        reason: str = "",
    ) -> AffectSnapshot:
        pid = persona_id or self.personas.get_active_persona_id(
            self.config.default_persona, conversation_id=conversation_id
        )
        return self.affect.apply_delta(
            pid,
            deltas,
            affection_delta=affection_delta,
            guard_delta=guard_delta,
            reason=reason,
        )

    # ---------- 日记本（SQLite + Markdown 双写，按角色/work 严格隔离） ----------

    def resolve_diary_owner(
        self, owner_key: str | None = None, *, conversation_id: str | None = None
    ) -> tuple[str, str]:
        sc, pid = self.personas.resolve_session_context(
            self.config.default_scenario,
            self.config.default_persona,
            conversation_id=conversation_id,
        )
        if owner_key and owner_key.strip():
            key = owner_key.strip()
        elif sc == "work" or not pid or pid == "none":
            key = "work"
        else:
            key = pid
        return key, sc

    def write_diary(
        self,
        content: str,
        *,
        title: str = "",
        entry_date: str | None = None,
        tags: list[str] | None = None,
        owner_key: str | None = None,
        conversation_id: str | None = None,
    ) -> tuple[DiaryRecord, str | None]:
        key, sc = self.resolve_diary_owner(owner_key, conversation_id=conversation_id)
        snap = self.affect.get_state(key) if key != "work" else None
        rec, md_path = self.diaries.write_entry(
            owner_key=key,
            scenario=sc,
            content=content,
            title=title,
            entry_date=entry_date,
            tags=tags,
            affect_snapshot=snap,
        )
        return rec, str(md_path) if md_path else None

    def read_diary(
        self,
        *,
        owner_key: str | None = None,
        conversation_id: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        query: str | None = None,
        limit: int = 20,
    ) -> list[DiaryRecord]:
        key, _ = self.resolve_diary_owner(owner_key, conversation_id=conversation_id)
        return self.storage.list_diaries(
            owner_key=key,
            date_from=date_from,
            date_to=date_to,
            query=query,
            limit=limit,
        )

    # ---------- 生命周期上下文拼装（供 Hooks 调用） ----------

    def build_session_start_context(self, *, conversation_id: str | None = None) -> str:
        """SessionStart 钩子用：注入当前会话的场景契约、人设卡与核心档案。"""
        cid = (conversation_id or "").strip() or None
        sc, pid = self.personas.resolve_session_context(
            self.config.default_scenario,
            self.config.default_persona,
            conversation_id=cid,
            touch=bool(cid),
        )
        persona = self.storage.get_persona(pid, include_archived=False) if pid and pid != "none" else None
        eff_pid = persona.persona_id if persona is not None else "none"

        sections: list[str] = []
        contract = self.personas.build_contract_prompt(sc, persona)
        if contract:
            sections.append(contract)

        res = self.recall(
            "",
            scenario=sc,
            persona_id=eff_pid,
            conversation_id=cid,
            limit=0,
            include_core=True,
        )
        core_items: list[MemoryRecord] = res["core"]
        if core_items:
            lines = "\n".join(f"- [{m.scope}] {m.text}" for m in core_items)
            sections.append(f"【核心长期档案】\n{lines}")

        return "\n\n".join(sections)

    def build_turn_context(
        self,
        user_input: str,
        turn_index: int = 0,
        session_id: str = "default",
        *,
        conversation_id: str | None = None,
    ) -> str:
        """PreInvocation 钩子用：精简注入本轮相关记忆 + 多维情绪快照 + 风格示例。"""
        cid = (conversation_id or "").strip() or None
        sc, pid = self.personas.resolve_session_context(
            self.config.default_scenario,
            self.config.default_persona,
            conversation_id=cid,
            touch=bool(cid),
            bump_turn=bool(cid),
        )
        persona = self.storage.get_persona(pid, include_archived=False) if pid and pid != "none" else None
        eff_pid = persona.persona_id if persona is not None else "none"

        res = self.recall(
            user_input,
            scenario=sc,
            persona_id=eff_pid,
            conversation_id=cid,
            limit=self.config.recall_limit,
            include_core=False,
            mark_recalled=True,
        )
        hits: list[ScoredMemory] = res["hits"]

        header = f"[Anima场景={sc} | 人设={eff_pid} | 会话={cid}]" if cid else f"[Anima场景={sc} | 人设={eff_pid}]"
        parts: list[str] = [header]

        if hits:
            mem_lines = "\n".join(f"- ({h.record.scope}) {h.record.text}" for h in hits)
            parts.append(f"【相关记忆召回】\n{mem_lines}")

        if persona is not None:
            if sc != "work":
                snap = self.affect.get_state(pid)
                parts.append(snap.format_prompt_line(persona.affect_baseline))

            rules, samples = self.personas.select_style_and_samples(
                persona=persona,
                query=user_input,
                turn_index=turn_index,
                style_limit=min(4, self.config.style_limit),
                sample_base=3,
                sample_min=1,
                session_seed=cid or session_id,
                scenario=sc,
            )
            if rules:
                parts.append("【习得风格约定】\n" + "\n".join(f"- {r}" for r in rules))
            if sc != "work" and samples and turn_index <= 3:
                sample_str = "\n".join(
                    f"用户: {s.get('user', '')}\n回复: {s.get('assistant', '')}"
                    for s in samples[:2]
                    if s.get("assistant")
                )
                if sample_str:
                    parts.append(f"【参考口吻示例（勿当当前事实）】\n{sample_str}")

        return "\n\n".join(parts)

    def _auto_capture_turn_memories(self, user_input: str, scenario: str, persona_id: str) -> list[str]:
        """Stop 钩子用：零 LLM 成本启发式捕获高置信度陈述句，减少对主对话工具弹窗的依赖。"""
        if not self.config.auto_capture_memories:
            return []
        text = user_input.strip()
        if not text or text.startswith(("/", "#")) or len(text) < 8 or len(text) > 220:
            return []

        captured_ids: list[str] = []
        for raw_clause in _SENTENCE_SPLIT_RE.findall(text):
            stripped = raw_clause.strip()
            if _QUESTION_HINT_RE.search(stripped):
                continue
            clause = stripped.strip(" ，,、；;。！？!")
            if len(clause) < 6 or len(clause) > 100:
                continue

            if scenario == "work":
                if _WORK_CAPTURE_RE.search(clause) and not _SHARED_RELATIONAL_GUARD_RE.search(clause):
                    try:
                        rec, st = self.remember(
                            clause,
                            scope="shared_work",
                            tier="long_term",
                            channel="work_protocol",
                            importance=0.65,
                            source="stop_hook",
                        )
                        if st == "created":
                            captured_ids.append(rec.id)
                    except Exception:
                        pass
            else:
                is_rel = bool(_SHARED_RELATIONAL_GUARD_RE.search(clause))
                is_pref = bool(_USER_CAPTURE_RE.search(clause))
                if not (is_rel or is_pref):
                    continue
                if is_rel or scenario == "rp":
                    if not persona_id or persona_id == "none":
                        continue
                    target_scope = "persona"
                    target_channel = "private_relation"
                    fact_text = clause
                else:
                    target_scope = "shared_user"
                    target_channel = "default"
                    # 第三人称化以符合 shared_user 规范
                    fact_text = re.sub(r"^记住[，,：:\s]*", "", clause)
                    if fact_text.startswith("我"):
                        fact_text = "用户" + fact_text[1:]
                try:
                    rec, st = self.remember(
                        fact_text,
                        scope=target_scope,
                        persona_id=persona_id if target_scope == "persona" else None,
                        tier="long_term",
                        channel=target_channel,
                        importance=0.65,
                        source="stop_hook",
                    )
                    if st == "created":
                        captured_ids.append(rec.id)
                except Exception:
                    pass

            if len(captured_ids) >= 2:
                break
        return captured_ids

    def process_turn_end(
        self, user_input: str, *, conversation_id: str | None = None
    ) -> dict[str, Any]:
        """Stop 钩子用：非阻塞快速感知情绪信号并静默捕获高置信度记忆。"""
        cid = (conversation_id or "").strip() or None
        sc, pid = self.personas.resolve_session_context(
            self.config.default_scenario,
            self.config.default_persona,
            conversation_id=cid,
            touch=bool(cid),
        )
        captured = self._auto_capture_turn_memories(user_input, sc, pid)
        if sc == "work" or not pid or pid == "none":
            return {
                "updated": False,
                "reason": "work_or_no_persona",
                "scenario": sc,
                "persona_id": pid,
                "conversation_id": cid,
                "captured_memories": captured,
            }
        snap = self.affect.quick_sense_turn(pid, user_input)
        return {
            "updated": snap is not None,
            "scenario": sc,
            "persona_id": pid,
            "conversation_id": cid,
            "affect": snap.to_dict() if snap else None,
            "captured_memories": captured,
        }

    def status_summary(self, *, conversation_id: str | None = None) -> dict[str, Any]:
        cid = (conversation_id or "").strip() or None
        sc, pid = self.personas.resolve_session_context(
            self.config.default_scenario,
            self.config.default_persona,
            conversation_id=cid,
        )
        counts = self.storage.count_memories(include_archived=False)
        snap = self.affect.get_state(pid) if pid and pid != "none" else None
        active_sessions = self.storage.list_active_sessions()
        return {
            "scenario": sc,
            "active_persona": pid,
            "conversation_id": cid,
            "active_sessions": [
                {
                    "conversation_id": s.conversation_id,
                    "scenario": s.scenario,
                    "active_persona": s.active_persona,
                    "last_seen_at": s.last_seen_at,
                }
                for s in active_sessions
            ],
            "personas": [p.persona_id for p in self.storage.list_personas()],
            "memory_counts": counts,
            "diary_counts": self.storage.count_diaries(),
            "embedding_model_cached": self.embedder.is_model_cached(),
            "embedding_enabled": self.config.embedding_enabled,
            "affect": snap.to_dict() if snap else None,
            "db_path": str(self.config.db_path),
        }
