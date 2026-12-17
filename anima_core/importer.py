"""只读迁移器：从本机 DSH 的 Lume / 鱼的记忆 / 飞鱼情绪只读复制测试数据。"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .engine import AnimaEngine
from .tokenizer import is_near_duplicate_text

_WORK_KEYWORDS_RE = re.compile(
    r"Unity|UE5|Python|Rust|TypeScript|Git|代码|游戏开发|插件|报错|脚本|工作区|仓库",
    re.IGNORECASE,
)
_PERSONA_RELATION_RE = re.compile(
    r"人设|角色卡|日记|灵魂|叫我|准许|羞辱|思考过程|口吻|嘴硬|傲娇|"
    r"我们|跟我|让我|对我|把我|给我|要我|问我|和我|陪我|嫌我|试我|离开我|喜欢我|爱我|哄我|逗我|现在的我|这样的我|是我自己|我自己|"
    r"陪着他|陪聊|不离开|动作描写|主人|约定|赌约|打了个赌|排程|闹钟|QQ|小任务收尾"
)
_CORE_FACT_RE = re.compile(r"住在|底线|准许|人设卡|名字|叫他|所有，任何人")

# 通用高架子/傲娇角色参考基线，可通过参数覆盖
TSUNDERE_BASELINE = {
    "joy": 0.30,
    "trust": 0.42,
    "anticipation": 0.48,
    "surprise": 0.18,
    "sadness": 0.12,
    "fear": 0.14,
    "anger": 0.22,
    "disgust": 0.20,
    "affection": 0.52,
    "guard": 0.68,
}


def _parse_ts(raw: Any) -> float | None:
    if isinstance(raw, (int, float)):
        val = float(raw)
        # 兼容毫秒时间戳
        return val / 1000.0 if val > 1e11 else val
    if isinstance(raw, str) and raw.strip():
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
        except Exception:
            return None
    return None


def classify_memory_scope(text: str, source_file: str = "", tags: list[str] | None = None) -> tuple[str, str]:
    """根据内容、来源工作区与标签智能划分 (scope, tier)。"""
    joined = f"{text} {' '.join(tags or [])}"
    if "PythonProject" in source_file or "Steam-Game-Development" in source_file:
        scope = "shared_work"
    elif _PERSONA_RELATION_RE.search(joined):
        scope = "persona"
    elif _WORK_KEYWORDS_RE.search(joined):
        scope = "shared_work"
    else:
        scope = "shared_user"

    tier = "core" if _CORE_FACT_RE.search(text) else "long_term"
    return scope, tier


def import_dsh_readonly(
    engine: AnimaEngine,
    dsh_home: Path | None = None,
    *,
    compute_embeddings: bool = False,
    max_fish_memories: int = 400,
) -> dict[str, Any]:
    """
    只读扫描 ~/.dsh 目录，把 Lume 人设、记忆、风格规则与鱼的记忆复制进 AnimaEngine。
    绝不修改源目录任何文件。
    """
    root = Path(dsh_home) if dsh_home else (Path.home() / ".dsh")
    report: dict[str, Any] = {
        "dsh_home": str(root),
        "personas_imported": 0,
        "style_rules_imported": 0,
        "lume_memories_imported": 0,
        "fish_memories_imported": 0,
        "skipped_duplicates": 0,
    }

    # 已有活跃记忆用于跨 scope 模糊去重，避免 lume 与 fish 同义词条重复入库
    seen_texts: list[str] = [
        m.text for m in engine.storage.list_memories(include_archived=False, limit=2000)
    ]

    def _is_fuzzy_dup(candidate: str) -> bool:
        for prev in seen_texts:
            if is_near_duplicate_text(prev, candidate, jaccard_threshold=0.72):
                return True
        return False

    # 1. 只读读取 lume_persona_identity.json
    imported_persona_ids: list[str] = []
    lume_file = root / "storages" / "lume_persona_identity.json"
    if lume_file.exists():
        data = json.loads(lume_file.read_text(encoding="utf-8"))
        tables = data.get("tables", {})

        for pid, pinfo in tables.get("custom_personas", {}).items():
            imported_persona_ids.append(pid)
            engine.upsert_persona(
                persona_id=pid,
                display_name=pinfo.get("displayName", pid),
                description=pinfo.get("description", ""),
                prompt_text=pinfo.get("promptText", ""),
                corpus=pinfo.get("corpus", []),
            )
            report["personas_imported"] += 1

        for pid, rules in tables.get("style_rules", {}).items():
            for item in rules:
                rule_text = (item.get("rule") or "").strip()
                # 过滤 Lume 旧版截断残缺的反馈句
                if not rule_text or rule_text.startswith("用户反馈是："):
                    continue
                engine.personas.add_style_rule(pid, rule_text)
                report["style_rules_imported"] += 1

        for pid, facts in tables.get("memory_facts", {}).items():
            for fact in facts:
                text = (fact.get("text") or "").strip()
                if not text:
                    continue
                if _is_fuzzy_dup(text):
                    report["skipped_duplicates"] += 1
                    continue
                scope, tier = classify_memory_scope(text)
                if fact.get("scope") == "temporary" and tier != "core":
                    tier = "episodic"
                raw_ts = fact.get("at") or fact.get("createdAt") or fact.get("updatedAt") or fact.get("timestamp")
                parsed_ts = _parse_ts(raw_ts)
                ep_type = "stated" if parsed_ts is not None else "unknown"
                rec, status = engine.remember(
                    text,
                    scope=scope,
                    persona_id=pid if scope == "persona" else None,
                    tier=tier,
                    importance=0.9 if tier == "core" else 0.72,
                    epistemic_type=ep_type,
                    source="import:lume",
                    created_at=parsed_ts,
                    updated_at=parsed_ts,
                    compute_embedding=compute_embeddings,
                )
                if status == "duplicate":
                    report["skipped_duplicates"] += 1
                else:
                    seen_texts.append(rec.text)
                    report["lume_memories_imported"] += 1

    # 2. 只读读取 fish-memory/*.json（排除 .bak）
    fish_dir = root / "fish-memory"
    if fish_dir.exists():
        # 优先读取工作区级文件，再按重要度排序截断
        json_files = sorted(
            [p for p in fish_dir.glob("*.json") if not p.name.endswith(".bak.json")],
            key=lambda p: (0 if p.name.startswith("ws_") else 1, p.name),
        )
        candidates: list[tuple[float, str, dict[str, Any]]] = []
        for jf in json_files:
            try:
                raw = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for mem in raw.get("memories", []):
                text = (mem.get("text") or "").strip()
                if not text or len(text) < 4:
                    continue
                imp = float(mem.get("importance") or 0.5)
                candidates.append((imp, jf.name, mem))

        candidates.sort(key=lambda x: x[0], reverse=True)
        imported_fish = 0
        for imp, fname, mem in candidates:
            if imported_fish >= max_fish_memories:
                break
            text = mem["text"].strip()
            if _is_fuzzy_dup(text):
                report["skipped_duplicates"] += 1
                continue
            tags = [str(t) for t in mem.get("tags") or []]
            scope, tier = classify_memory_scope(text, source_file=fname, tags=tags)
            if mem.get("category") == "stable_profile" and imp >= 0.9:
                tier = "long_term"
            elif mem.get("category") == "event" and tier != "core":
                tier = "episodic"

            fallback_pid = imported_persona_ids[0] if imported_persona_ids else None
            active_pid = fallback_pid if scope == "persona" else None
            # 确保即使没有先导入 lume 也能落盘
            if scope == "persona" and (not active_pid or engine.storage.get_persona(active_pid) is None):
                scope = "shared_user"
                active_pid = None

            raw_ts = mem.get("at") or mem.get("createdAt") or mem.get("updatedAt") or mem.get("timestamp")
            parsed_ts = _parse_ts(raw_ts)
            ep_type = "stated" if parsed_ts is not None else "unknown"
            rec, status = engine.remember(
                text,
                scope=scope,
                persona_id=active_pid,
                tier=tier,
                tags=tags,
                importance=imp,
                epistemic_type=ep_type,
                emotion_tag=mem.get("emotion") if isinstance(mem.get("emotion"), str) else None,
                source=f"import:fish:{fname}",
                created_at=parsed_ts,
                updated_at=parsed_ts,
                compute_embedding=compute_embeddings,
            )
            if status == "duplicate":
                report["skipped_duplicates"] += 1
            else:
                seen_texts.append(rec.text)
                imported_fish += 1
        report["fish_memories_imported"] = imported_fish

    # 3. 只读参考 feiyu-mood 初始化情绪状态（不改写基线，只同步初始值）
    mood_file = root / "feiyu-mood" / "state.json"
    target_pid = imported_persona_ids[0] if imported_persona_ids else None
    if mood_file.exists() and target_pid and engine.storage.get_persona(target_pid) is not None:
        try:
            mraw = json.loads(mood_file.read_text(encoding="utf-8"))
            default_mood = mraw.get("moods", {}).get("__default__")
            if isinstance(default_mood, dict):
                dims = default_mood.get("dims", {})
                reason = str(default_mood.get("lastReason") or "")
                engine.update_affect(
                    {
                        "joy": (float(dims.get("happy", 1.0)) / 5.0) - 0.3,
                        "trust": (float(dims.get("sweet", 1.0)) / 5.0) - 0.3,
                        "sadness": (float(dims.get("sad", 0.0)) / 5.0) - 0.1,
                        "anger": (float(dims.get("angry", 0.0)) / 5.0) - 0.1,
                    },
                    persona_id=target_pid,
                    reason=f"[迁移初始态] {reason}"[:120],
                )
        except Exception:
            pass

    if compute_embeddings:
        report["embeddings_backfilled"] = engine.backfill_embeddings()

    return report
