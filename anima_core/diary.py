"""日记管理与 Markdown 双写模块：按 owner_key (角色ID / work) 彻底隔离并附带情感快照。"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .affect import AffectSnapshot, DIM_LABELS_ZH
from .storage import AnimaStorage, DiaryRecord

_SAFE_KEY_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def sanitize_owner_key(owner_key: str) -> str:
    cleaned = _SAFE_KEY_RE.sub("_", owner_key.strip()).strip("._")
    return cleaned or "work"


def build_mood_snapshot(snap: AffectSnapshot | None) -> dict[str, Any]:
    """把写日记时的多维情感状态精简保存为可阅读与展示的快照。"""
    if snap is None:
        return {}
    top_dims = [
        {"dim": k, "label": DIM_LABELS_ZH.get(k, k), "value": round(v, 3)}
        for k, v in sorted(snap.dims.items(), key=lambda kv: kv[1], reverse=True)[:3]
        if v >= 0.25
    ]
    return {
        "affection": round(snap.affection, 3),
        "guard": round(snap.guard, 3),
        "top_dims": top_dims,
        "dims": {k: round(v, 3) for k, v in snap.dims.items()},
        "last_reason": snap.last_reason,
    }


def format_mood_summary(snapshot: dict[str, Any]) -> str:
    if not snapshot:
        return ""
    parts: list[str] = []
    if "affection" in snapshot and "guard" in snapshot:
        parts.append(f"好感 {snapshot['affection']:.2f} / 架子 {snapshot['guard']:.2f}")
    top_dims = snapshot.get("top_dims") or []
    if top_dims:
        parts.append("、".join(f"{d['label']}({d['value']:.2f})" for d in top_dims))
    if snapshot.get("last_reason"):
        parts.append(f"触因：{snapshot['last_reason']}")
    return " | ".join(parts)


class DiaryManager:
    """SQLite + 本地 Markdown 文件双写日记管理器。"""

    def __init__(self, storage: AnimaStorage, diaries_root: Path) -> None:
        self.storage = storage
        self.diaries_root = Path(diaries_root)

    def markdown_path(self, owner_key: str, entry_date: str) -> Path:
        if not _DATE_RE.match(entry_date):
            raise ValueError("entry_date must be formatted as YYYY-MM-DD")
        safe_owner = sanitize_owner_key(owner_key)
        return self.diaries_root / safe_owner / f"{entry_date}.md"

    def sync_markdown_for_day(self, owner_key: str, entry_date: str) -> Path | None:
        """以 SQLite 为真源重渲染当天的 Markdown 文件；若当天已无记录则清理空文件。"""
        entries = self.storage.list_diaries(
            owner_key=owner_key,
            date_from=entry_date,
            date_to=entry_date,
            limit=200,
        )
        # 按时间正序渲染进一天内的 Markdown 文档
        entries.sort(key=lambda e: e.created_at)
        target = self.markdown_path(owner_key, entry_date)
        if not entries:
            if target.exists():
                target.unlink()
            return None

        target.parent.mkdir(parents=True, exist_ok=True)
        persona = None if owner_key == "work" else self.storage.get_persona(owner_key)
        header_name = "工作与学习日志 (work)" if owner_key == "work" else (
            f"{persona.display_name}（{owner_key}）" if persona else owner_key
        )

        lines: list[str] = [f"# {entry_date} · {header_name}", ""]
        for rec in entries:
            hhmm = datetime.fromtimestamp(rec.created_at).strftime("%H:%M")
            heading = f"## {hhmm} {rec.title}".strip() if rec.title else f"## {hhmm}"
            lines.append(heading)
            mood_line = format_mood_summary(rec.mood_snapshot)
            if mood_line:
                lines.append(f"> 心境快照：{mood_line}")
            if rec.tags:
                lines.append(f"> 标签：{'、'.join(rec.tags)}")
            lines.append("")
            lines.append(rec.content)
            lines.append("")
            lines.append("---")
            lines.append("")

        target.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        return target

    def write_entry(
        self,
        *,
        owner_key: str,
        scenario: str,
        content: str,
        title: str = "",
        entry_date: str | None = None,
        tags: list[str] | None = None,
        affect_snapshot: AffectSnapshot | None = None,
        created_at: float | None = None,
    ) -> tuple[DiaryRecord, Path | None]:
        date_str = entry_date.strip() if entry_date else datetime.now().strftime("%Y-%m-%d")
        if not _DATE_RE.match(date_str):
            raise ValueError("entry_date must be YYYY-MM-DD")
        mood_dict = build_mood_snapshot(affect_snapshot) if owner_key != "work" else {}
        rec = self.storage.insert_diary(
            owner_key=owner_key,
            scenario=scenario,
            entry_date=date_str,
            title=title,
            content=content,
            mood_snapshot=mood_dict,
            tags=tags,
            created_at=created_at,
        )
        md_path = self.sync_markdown_for_day(owner_key, date_str)
        return rec, md_path

    def update_entry(
        self,
        diary_id: str,
        *,
        title: str | None = None,
        content: str | None = None,
        tags: list[str] | None = None,
        entry_date: str | None = None,
    ) -> tuple[DiaryRecord, Path | None]:
        old = self.storage.get_diary(diary_id)
        if not old:
            raise ValueError(f"Diary entry not found: {diary_id}")
        if entry_date is not None and not _DATE_RE.match(entry_date.strip()):
            raise ValueError("entry_date must be YYYY-MM-DD")
        updated = self.storage.update_diary(
            diary_id, title=title, content=content, tags=tags, entry_date=entry_date
        )
        assert updated is not None
        if old.entry_date != updated.entry_date:
            self.sync_markdown_for_day(old.owner_key, old.entry_date)
        md_path = self.sync_markdown_for_day(updated.owner_key, updated.entry_date)
        return updated, md_path

    def delete_entry(self, diary_id: str) -> bool:
        old = self.storage.get_diary(diary_id)
        if not old:
            return False
        ok = self.storage.delete_diary(diary_id)
        if ok:
            self.sync_markdown_for_day(old.owner_key, old.entry_date)
        return ok
