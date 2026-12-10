"""SQLite 持久化存储层：双作用域记忆、人设档案、风格规则、语料摘录与多维情感状态。"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


VALID_SCOPES = frozenset({"shared_user", "shared_work", "persona"})
VALID_TIERS = frozenset({"core", "long_term", "episodic", "temporary"})
VALID_SCENARIOS = frozenset({"daily", "rp", "work"})


@dataclass
class MemoryRecord:
    id: str
    scope: str
    persona_id: str | None
    tier: str
    text: str
    tags: list[str] = field(default_factory=list)
    importance: float = 0.6
    confidence: float = 1.0
    emotion_tag: str | None = None
    source: str = "manual"
    created_at: float = 0.0
    updated_at: float = 0.0
    last_recalled_at: float | None = None
    recall_count: int = 0
    expires_at: float | None = None
    archived: bool = False
    superseded_by: str | None = None
    embedding: np.ndarray | None = None


@dataclass
class PersonaProfile:
    persona_id: str
    display_name: str
    description: str
    prompt_text: str
    corpus: list[dict[str, str]] = field(default_factory=list)
    affect_baseline: dict[str, float] = field(default_factory=dict)
    created_at: float = 0.0
    updated_at: float = 0.0


@dataclass
class DiaryRecord:
    id: str
    owner_key: str
    scenario: str
    entry_date: str
    title: str
    content: str
    mood_snapshot: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0


class AnimaStorage:
    """线程安全的本地 SQLite 存储封装（WAL 模式）。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                persona_id TEXT,
                tier TEXT NOT NULL DEFAULT 'long_term',
                text TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                importance REAL NOT NULL DEFAULT 0.6,
                confidence REAL NOT NULL DEFAULT 1.0,
                emotion_tag TEXT,
                source TEXT NOT NULL DEFAULT 'manual',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                last_recalled_at REAL,
                recall_count INTEGER NOT NULL DEFAULT 0,
                expires_at REAL,
                archived INTEGER NOT NULL DEFAULT 0,
                superseded_by TEXT,
                embedding BLOB
            );

            CREATE INDEX IF NOT EXISTS idx_memories_scope_active
                ON memories(scope, persona_id, archived, tier);

            CREATE TABLE IF NOT EXISTS personas (
                persona_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                prompt_text TEXT NOT NULL DEFAULT '',
                corpus_json TEXT NOT NULL DEFAULT '[]',
                affect_baseline_json TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS style_rules (
                id TEXT PRIMARY KEY,
                persona_id TEXT NOT NULL,
                rule TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_style_persona ON style_rules(persona_id);

            CREATE TABLE IF NOT EXISTS corpus_pins (
                id TEXT PRIMARY KEY,
                persona_id TEXT NOT NULL,
                user_text TEXT NOT NULL,
                assistant_text TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_pins_persona ON corpus_pins(persona_id);

            CREATE TABLE IF NOT EXISTS affect_states (
                persona_id TEXT PRIMARY KEY,
                dims_json TEXT NOT NULL,
                affection REAL NOT NULL DEFAULT 0.45,
                guard REAL NOT NULL DEFAULT 0.35,
                last_reason TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS runtime_state (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS diaries (
                id TEXT PRIMARY KEY,
                owner_key TEXT NOT NULL,
                scenario TEXT NOT NULL,
                entry_date TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                mood_snapshot_json TEXT NOT NULL DEFAULT '{}',
                tags_json TEXT NOT NULL DEFAULT '[]',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_diaries_owner_date
                ON diaries(owner_key, entry_date DESC, created_at DESC);
            """
        )
        self.conn.commit()

    # ---------- Runtime Key-Value ----------

    def get_state(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute(
            "SELECT value_json FROM runtime_state WHERE key = ?", (key,)
        ).fetchone()
        if not row:
            return default
        try:
            return json.loads(row["value_json"])
        except Exception:
            return default

    def set_state(self, key: str, value: Any) -> None:
        now = time.time()
        self.conn.execute(
            """
            INSERT INTO runtime_state(key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (key, json.dumps(value, ensure_ascii=False), now),
        )
        self.conn.commit()

    # ---------- Memories ----------

    def _row_to_memory(self, row: sqlite3.Row) -> MemoryRecord:
        emb = None
        if row["embedding"] is not None:
            emb = np.frombuffer(row["embedding"], dtype=np.float32).copy()
        return MemoryRecord(
            id=row["id"],
            scope=row["scope"],
            persona_id=row["persona_id"],
            tier=row["tier"],
            text=row["text"],
            tags=json.loads(row["tags_json"] or "[]"),
            importance=float(row["importance"]),
            confidence=float(row["confidence"]),
            emotion_tag=row["emotion_tag"],
            source=row["source"],
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            last_recalled_at=row["last_recalled_at"],
            recall_count=int(row["recall_count"]),
            expires_at=row["expires_at"],
            archived=bool(row["archived"]),
            superseded_by=row["superseded_by"],
            embedding=emb,
        )

    def insert_memory(
        self,
        *,
        text: str,
        scope: str = "shared_user",
        persona_id: str | None = None,
        tier: str = "long_term",
        tags: list[str] | None = None,
        importance: float = 0.6,
        confidence: float = 1.0,
        emotion_tag: str | None = None,
        source: str = "manual",
        created_at: float | None = None,
        expires_at: float | None = None,
        embedding: np.ndarray | None = None,
        memory_id: str | None = None,
    ) -> MemoryRecord:
        if scope not in VALID_SCOPES:
            raise ValueError(f"Invalid scope: {scope}")
        if tier not in VALID_TIERS:
            raise ValueError(f"Invalid tier: {tier}")
        if scope == "persona" and not persona_id:
            raise ValueError("persona_id is required when scope == 'persona'")

        now = time.time()
        ts = float(created_at) if created_at is not None else now
        mid = memory_id or f"mem_{uuid.uuid4().hex[:12]}"
        emb_blob = embedding.astype(np.float32).tobytes() if embedding is not None else None
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        imp = max(0.0, min(1.0, float(importance)))
        conf = max(0.0, min(1.0, float(confidence)))

        self.conn.execute(
            """
            INSERT INTO memories (
                id, scope, persona_id, tier, text, tags_json, importance,
                confidence, emotion_tag, source, created_at, updated_at,
                expires_at, archived, embedding
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                mid,
                scope,
                persona_id if scope == "persona" else None,
                tier,
                text.strip(),
                json.dumps(clean_tags, ensure_ascii=False),
                imp,
                conf,
                emotion_tag,
                source,
                ts,
                now,
                expires_at,
                emb_blob,
            ),
        )
        self.conn.commit()
        rec = self.get_memory(mid)
        assert rec is not None
        return rec

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        row = self.conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_memory(row) if row else None

    def list_memories(
        self,
        *,
        scopes: list[str] | None = None,
        persona_id: str | None = None,
        include_archived: bool = False,
        tier: str | None = None,
        limit: int = 500,
    ) -> list[MemoryRecord]:
        clauses: list[str] = []
        params: list[Any] = []

        if not include_archived:
            now = time.time()
            clauses.append("archived = 0")
            clauses.append("(expires_at IS NULL OR expires_at > ?)")
            params.append(now)

        if tier:
            clauses.append("tier = ?")
            params.append(tier)

        if scopes:
            scope_parts: list[str] = []
            for sc in scopes:
                if sc == "persona":
                    if persona_id:
                        scope_parts.append("(scope = 'persona' AND persona_id = ?)")
                        params.append(persona_id)
                else:
                    scope_parts.append("scope = ?")
                    params.append(sc)
            if not scope_parts:
                return []
            clauses.append("(" + " OR ".join(scope_parts) + ")")

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM memories {where_sql} ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def update_embedding(self, memory_id: str, embedding: np.ndarray) -> None:
        self.conn.execute(
            "UPDATE memories SET embedding = ? WHERE id = ?",
            (embedding.astype(np.float32).tobytes(), memory_id),
        )
        self.conn.commit()

    def mark_recalled(self, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        now = time.time()
        placeholders = ",".join("?" for _ in memory_ids)
        self.conn.execute(
            f"UPDATE memories SET last_recalled_at = ?, recall_count = recall_count + 1 WHERE id IN ({placeholders})",
            [now, *memory_ids],
        )
        self.conn.commit()

    def archive_memory(self, memory_id: str, superseded_by: str | None = None) -> bool:
        cur = self.conn.execute(
            "UPDATE memories SET archived = 1, superseded_by = ?, updated_at = ? WHERE id = ?",
            (superseded_by, time.time(), memory_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def update_memory_scope(
        self, memory_id: str, scope: str, persona_id: str | None = None
    ) -> bool:
        if scope not in VALID_SCOPES:
            raise ValueError(f"Invalid scope: {scope}")
        if scope == "persona" and not persona_id:
            raise ValueError("persona_id is required when scope == 'persona'")
        cur = self.conn.execute(
            "UPDATE memories SET scope = ?, persona_id = ?, updated_at = ? WHERE id = ?",
            (scope, persona_id if scope == "persona" else None, time.time(), memory_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def update_memory_fields(
        self,
        memory_id: str,
        *,
        text: str | None = None,
        scope: str | None = None,
        persona_id: str | None = None,
        tier: str | None = None,
        importance: float | None = None,
        tags: list[str] | None = None,
        archived: bool | None = None,
        embedding: np.ndarray | None = None,
    ) -> MemoryRecord | None:
        existing = self.get_memory(memory_id)
        if not existing:
            return None
        new_text = text.strip() if text is not None else existing.text
        if not new_text:
            raise ValueError("Memory text cannot be empty")
        new_scope = scope if scope is not None else existing.scope
        if new_scope not in VALID_SCOPES:
            raise ValueError(f"Invalid scope: {new_scope}")
        new_pid = (persona_id if persona_id is not None else existing.persona_id) if new_scope == "persona" else None
        if new_scope == "persona" and not new_pid:
            raise ValueError("persona_id is required when scope == 'persona'")
        new_tier = tier if tier is not None else existing.tier
        if new_tier not in VALID_TIERS:
            raise ValueError(f"Invalid tier: {new_tier}")
        new_imp = max(0.0, min(1.0, float(importance))) if importance is not None else existing.importance
        new_tags = [str(t).strip() for t in tags if str(t).strip()] if tags is not None else existing.tags
        new_arch = int(bool(archived)) if archived is not None else int(existing.archived)
        emb_blob = (
            embedding.astype(np.float32).tobytes()
            if embedding is not None
            else (existing.embedding.astype(np.float32).tobytes() if existing.embedding is not None else None)
        )
        self.conn.execute(
            """
            UPDATE memories
            SET text = ?, scope = ?, persona_id = ?, tier = ?, importance = ?,
                tags_json = ?, archived = ?, updated_at = ?, embedding = ?
            WHERE id = ?
            """,
            (
                new_text,
                new_scope,
                new_pid,
                new_tier,
                new_imp,
                json.dumps(new_tags, ensure_ascii=False),
                new_arch,
                time.time(),
                emb_blob,
                memory_id,
            ),
        )
        self.conn.commit()
        return self.get_memory(memory_id)

    def delete_memory(self, memory_id: str) -> bool:
        cur = self.conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def count_memories(self, include_archived: bool = False) -> dict[str, int]:
        where = "" if include_archived else "WHERE archived = 0"
        rows = self.conn.execute(
            f"SELECT scope, COUNT(*) as cnt FROM memories {where} GROUP BY scope"
        ).fetchall()
        return {r["scope"]: int(r["cnt"]) for r in rows}

    # ---------- Personas ----------

    def upsert_persona(self, persona: PersonaProfile) -> None:
        now = time.time()
        created = persona.created_at or now
        self.conn.execute(
            """
            INSERT INTO personas (
                persona_id, display_name, description, prompt_text,
                corpus_json, affect_baseline_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(persona_id) DO UPDATE SET
                display_name = excluded.display_name,
                description = excluded.description,
                prompt_text = excluded.prompt_text,
                corpus_json = excluded.corpus_json,
                affect_baseline_json = excluded.affect_baseline_json,
                updated_at = excluded.updated_at
            """,
            (
                persona.persona_id,
                persona.display_name,
                persona.description,
                persona.prompt_text,
                json.dumps(persona.corpus, ensure_ascii=False),
                json.dumps(persona.affect_baseline, ensure_ascii=False),
                created,
                now,
            ),
        )
        self.conn.commit()

    def get_persona(self, persona_id: str) -> PersonaProfile | None:
        row = self.conn.execute(
            "SELECT * FROM personas WHERE persona_id = ?", (persona_id,)
        ).fetchone()
        if not row:
            return None
        return PersonaProfile(
            persona_id=row["persona_id"],
            display_name=row["display_name"],
            description=row["description"],
            prompt_text=row["prompt_text"],
            corpus=json.loads(row["corpus_json"] or "[]"),
            affect_baseline=json.loads(row["affect_baseline_json"] or "{}"),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def list_personas(self) -> list[PersonaProfile]:
        rows = self.conn.execute("SELECT * FROM personas ORDER BY persona_id").fetchall()
        return [
            PersonaProfile(
                persona_id=r["persona_id"],
                display_name=r["display_name"],
                description=r["description"],
                prompt_text=r["prompt_text"],
                corpus=json.loads(r["corpus_json"] or "[]"),
                affect_baseline=json.loads(r["affect_baseline_json"] or "{}"),
                created_at=float(r["created_at"]),
                updated_at=float(r["updated_at"]),
            )
            for r in rows
        ]

    # ---------- Style Rules & Corpus Pins ----------

    def list_style_rules(self, persona_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, rule, created_at FROM style_rules WHERE persona_id = ? ORDER BY created_at ASC",
            (persona_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def add_style_rule(self, persona_id: str, rule: str, replace_id: str | None = None) -> str:
        now = time.time()
        if replace_id:
            self.conn.execute(
                "UPDATE style_rules SET rule = ?, created_at = ? WHERE id = ?",
                (rule.strip(), now, replace_id),
            )
            self.conn.commit()
            return replace_id
        rid = f"sty_{uuid.uuid4().hex[:10]}"
        self.conn.execute(
            "INSERT INTO style_rules(id, persona_id, rule, created_at) VALUES (?, ?, ?, ?)",
            (rid, persona_id, rule.strip(), now),
        )
        self.conn.commit()
        return rid

    def list_corpus_pins(self, persona_id: str, limit: int = 12) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, user_text, assistant_text, created_at FROM corpus_pins WHERE persona_id = ? ORDER BY created_at DESC LIMIT ?",
            (persona_id, limit),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "user": r["user_text"],
                "assistant": r["assistant_text"],
                "created_at": float(r["created_at"]),
            }
            for r in rows
        ]

    def add_corpus_pin(self, persona_id: str, user_text: str, assistant_text: str) -> str:
        pid = f"pin_{uuid.uuid4().hex[:10]}"
        self.conn.execute(
            "INSERT INTO corpus_pins(id, persona_id, user_text, assistant_text, created_at) VALUES (?, ?, ?, ?, ?)",
            (pid, persona_id, user_text.strip(), assistant_text.strip(), time.time()),
        )
        self.conn.commit()
        return pid

    def delete_style_rule(self, rule_id: str) -> bool:
        cur = self.conn.execute("DELETE FROM style_rules WHERE id = ?", (rule_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def delete_corpus_pin(self, pin_id: str) -> bool:
        cur = self.conn.execute("DELETE FROM corpus_pins WHERE id = ?", (pin_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def delete_persona(self, persona_id: str) -> bool:
        cur = self.conn.execute("DELETE FROM personas WHERE persona_id = ?", (persona_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def delete_affect_state(self, persona_id: str) -> bool:
        cur = self.conn.execute("DELETE FROM affect_states WHERE persona_id = ?", (persona_id,))
        self.conn.commit()
        return cur.rowcount > 0

    # ---------- Affect States ----------

    def get_affect_raw(self, persona_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM affect_states WHERE persona_id = ?", (persona_id,)
        ).fetchone()
        if not row:
            return None
        return {
            "persona_id": row["persona_id"],
            "dims": json.loads(row["dims_json"]),
            "affection": float(row["affection"]),
            "guard": float(row["guard"]),
            "last_reason": row["last_reason"],
            "updated_at": float(row["updated_at"]),
        }

    def save_affect_raw(
        self,
        persona_id: str,
        dims: dict[str, float],
        affection: float,
        guard: float,
        last_reason: str,
        updated_at: float | None = None,
    ) -> None:
        ts = updated_at if updated_at is not None else time.time()
        self.conn.execute(
            """
            INSERT INTO affect_states(persona_id, dims_json, affection, guard, last_reason, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(persona_id) DO UPDATE SET
                dims_json = excluded.dims_json,
                affection = excluded.affection,
                guard = excluded.guard,
                last_reason = excluded.last_reason,
                updated_at = excluded.updated_at
            """,
            (
                persona_id,
                json.dumps(dims, ensure_ascii=False),
                affection,
                guard,
                last_reason,
                ts,
            ),
        )
        self.conn.commit()

    # ---------- Diaries ----------

    def _row_to_diary(self, row: sqlite3.Row) -> DiaryRecord:
        return DiaryRecord(
            id=row["id"],
            owner_key=row["owner_key"],
            scenario=row["scenario"],
            entry_date=row["entry_date"],
            title=row["title"],
            content=row["content"],
            mood_snapshot=json.loads(row["mood_snapshot_json"] or "{}"),
            tags=json.loads(row["tags_json"] or "[]"),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def insert_diary(
        self,
        *,
        owner_key: str,
        scenario: str,
        entry_date: str,
        title: str,
        content: str,
        mood_snapshot: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        created_at: float | None = None,
    ) -> DiaryRecord:
        clean_owner = owner_key.strip()
        if not clean_owner:
            raise ValueError("owner_key cannot be empty")
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("Diary content cannot be empty")
        now = time.time()
        ts = float(created_at) if created_at is not None else now
        did = f"dia_{uuid.uuid4().hex[:12]}"
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        self.conn.execute(
            """
            INSERT INTO diaries (
                id, owner_key, scenario, entry_date, title, content,
                mood_snapshot_json, tags_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                did,
                clean_owner,
                scenario,
                entry_date.strip(),
                title.strip(),
                clean_content,
                json.dumps(mood_snapshot or {}, ensure_ascii=False),
                json.dumps(clean_tags, ensure_ascii=False),
                ts,
                now,
            ),
        )
        self.conn.commit()
        rec = self.get_diary(did)
        assert rec is not None
        return rec

    def get_diary(self, diary_id: str) -> DiaryRecord | None:
        row = self.conn.execute("SELECT * FROM diaries WHERE id = ?", (diary_id,)).fetchone()
        return self._row_to_diary(row) if row else None

    def list_diaries(
        self,
        *,
        owner_key: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        query: str | None = None,
        limit: int = 200,
    ) -> list[DiaryRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if owner_key:
            clauses.append("owner_key = ?")
            params.append(owner_key)
        if date_from:
            clauses.append("entry_date >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("entry_date <= ?")
            params.append(date_to)
        if query and query.strip():
            like = f"%{query.strip()}%"
            clauses.append("(title LIKE ? OR content LIKE ? OR tags_json LIKE ?)")
            params.extend([like, like, like])
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM diaries {where_sql} ORDER BY entry_date DESC, created_at DESC LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        return [self._row_to_diary(r) for r in rows]

    def update_diary(
        self,
        diary_id: str,
        *,
        title: str | None = None,
        content: str | None = None,
        tags: list[str] | None = None,
        entry_date: str | None = None,
    ) -> DiaryRecord | None:
        existing = self.get_diary(diary_id)
        if not existing:
            return None
        new_title = title.strip() if title is not None else existing.title
        new_content = content.strip() if content is not None else existing.content
        if not new_content:
            raise ValueError("Diary content cannot be empty")
        new_date = entry_date.strip() if entry_date is not None else existing.entry_date
        new_tags = [str(t).strip() for t in tags if str(t).strip()] if tags is not None else existing.tags
        self.conn.execute(
            """
            UPDATE diaries
            SET title = ?, content = ?, tags_json = ?, entry_date = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                new_title,
                new_content,
                json.dumps(new_tags, ensure_ascii=False),
                new_date,
                time.time(),
                diary_id,
            ),
        )
        self.conn.commit()
        return self.get_diary(diary_id)

    def delete_diary(self, diary_id: str) -> bool:
        cur = self.conn.execute("DELETE FROM diaries WHERE id = ?", (diary_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def count_diaries(self) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT owner_key, COUNT(*) as cnt FROM diaries GROUP BY owner_key"
        ).fetchall()
        return {r["owner_key"]: int(r["cnt"]) for r in rows}
