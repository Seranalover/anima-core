"""SQLite 持久化存储层：双作用域记忆、人设档案、风格规则、语料摘录与多维情感状态。"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

import numpy as np


VALID_SCOPES = frozenset({"shared_user", "shared_work", "persona"})
VALID_TIERS = frozenset({"core", "long_term", "episodic", "temporary"})
VALID_SCENARIOS = frozenset({"daily", "rp", "work"})
VALID_CHANNELS = frozenset({"default", "work_protocol", "private_relation"})
VALID_EPISTEMIC_TYPES = frozenset({"stated", "agreement", "inference", "belief", "unknown"})
SCHEMA_VERSION = 9

_SNIPPET_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_SNIPPET_WS_RE = re.compile(r"\s+")


def _compact_turn_snippet(text: str | None, max_len: int) -> str:
    if not text:
        return ""
    cleaned = _SNIPPET_CODE_BLOCK_RE.sub(" [代码] ", str(text))
    cleaned = _SNIPPET_WS_RE.sub(" ", cleaned).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(1, max_len - 1)].rstrip() + "…"


def _normalize_invariants(items: Any) -> list[str]:
    if not isinstance(items, (list, tuple)):
        return []
    out: list[str] = []
    for item in items:
        s = str(item or "").strip()
        if s and s not in out:
            out.append(s)
    return out


def _normalize_reference_images(items: Any, legacy_path: str = "") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    seen_ids: set[str] = set()
    if isinstance(items, (list, tuple)):
        for raw in items:
            if isinstance(raw, str):
                path = raw.strip()
                img_id = ""
                label = ""
                created_at = 0.0
            elif isinstance(raw, dict):
                path = str(raw.get("path") or "").strip()
                img_id = str(raw.get("id") or "").strip()
                label = str(raw.get("label") or "").strip()
                try:
                    created_at = float(raw.get("created_at") or 0.0)
                except (TypeError, ValueError):
                    created_at = 0.0
            else:
                continue
            if not path or path in seen_paths:
                continue
            if not img_id or img_id in seen_ids:
                img_id = f"ref_{uuid.uuid4().hex[:8]}"
            seen_paths.add(path)
            seen_ids.add(img_id)
            out.append({
                "id": img_id,
                "path": path,
                "label": label,
                "created_at": created_at,
            })
    leg = str(legacy_path or "").strip()
    if leg and leg not in seen_paths:
        out.insert(0, {
            "id": "ref_legacy",
            "path": leg,
            "label": "",
            "created_at": 0.0,
        })
    return out

_T = TypeVar("_T")


@dataclass
class MemoryRecord:
    id: str
    scope: str
    persona_id: str | None
    tier: str
    text: str
    channel: str = "default"
    tags: list[str] = field(default_factory=list)
    importance: float = 0.6
    confidence: float = 1.0
    epistemic_type: str = "unknown"
    evidence: list[dict[str, Any]] = field(default_factory=list)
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
    has_embedding: bool | None = None


@dataclass
class SessionState:
    conversation_id: str
    scenario: str
    active_persona: str
    previous_persona: str = "none"
    turn_count: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0
    last_seen_at: float = 0.0
    recent_turns: list[dict[str, Any]] = field(default_factory=list)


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
    archived: bool = False
    user_callname: str = ""
    user_pronoun: str = "他"
    self_pronoun: str = "我"
    core_invariants: list[str] = field(default_factory=list)
    rp_keep_core: bool = True
    recency_anchor_enabled: bool = True
    write_guard_enabled: bool = True
    avatar_path: str = ""
    reference_image_path: str = ""
    reference_images: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PersonaRevision:
    rev_id: str
    persona_id: str
    version: int
    snapshot: dict[str, Any]
    change_reason: str = ""
    source: str = "system"
    created_at: float = 0.0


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
    """线程安全的本地 SQLite 存储封装（WAL 模式 + RLock + 原生热备）。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tx_depth = 0
        self.conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            check_same_thread=False,
        )
        self.conn.row_factory = sqlite3.Row
        try:
            self._configure_connection()
            self._init_schema()
            self._migrate_schema_if_needed()
        except Exception:
            self.close()
            raise

    @staticmethod
    def _is_locked_error(exc: sqlite3.Error) -> bool:
        msg = str(exc).lower()
        return "locked" in msg or "busy" in msg

    def _run_with_retry(self, fn: Callable[[], _T], retries: int = 4) -> _T:
        delays = (0.04, 0.10, 0.22, 0.45)
        attempt = 0
        while True:
            try:
                return fn()
            except sqlite3.OperationalError as exc:
                if self._tx_depth > 0 or not self._is_locked_error(exc) or attempt >= retries:
                    raise
                try:
                    self.conn.rollback()
                except sqlite3.Error:
                    pass
                time.sleep(delays[min(attempt, len(delays) - 1)])
                attempt += 1

    def _configure_connection(self) -> None:
        def _apply() -> None:
            self.conn.execute("PRAGMA busy_timeout=15000;")
            self.conn.execute("PRAGMA foreign_keys=ON;")
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA synchronous=NORMAL;")

        with self._lock:
            self._run_with_retry(_apply)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """原子事务上下文：最外层开启 BEGIN IMMEDIATE，内部嵌套自动合入同一事务。"""
        with self._lock:
            started_outer = self._tx_depth == 0
            if started_outer:
                self._run_with_retry(lambda: self.conn.execute("BEGIN IMMEDIATE"))
            self._tx_depth += 1
            try:
                yield self.conn
            except Exception:
                self._tx_depth -= 1
                if started_outer:
                    try:
                        self.conn.rollback()
                    except sqlite3.Error:
                        pass
                raise
            else:
                self._tx_depth -= 1
                if started_outer:
                    self._run_with_retry(lambda: self.conn.commit())

    def _commit_if_needed(self) -> None:
        if self._tx_depth == 0:
            self.conn.commit()

    def _exec_write(self, fn: Callable[[], _T]) -> _T:
        with self._lock:
            if self._tx_depth > 0:
                return fn()

            def _op() -> _T:
                res = fn()
                self.conn.commit()
                return res

            return self._run_with_retry(_op)

    def _exec_read(self, fn: Callable[[], _T]) -> _T:
        with self._lock:
            return self._run_with_retry(fn)

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                persona_id TEXT,
                tier TEXT NOT NULL DEFAULT 'long_term',
                channel TEXT NOT NULL DEFAULT 'default',
                text TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                importance REAL NOT NULL DEFAULT 0.6,
                confidence REAL NOT NULL DEFAULT 1.0,
                epistemic_type TEXT NOT NULL DEFAULT 'unknown',
                evidence_json TEXT NOT NULL DEFAULT '[]',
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
                updated_at REAL NOT NULL,
                archived INTEGER NOT NULL DEFAULT 0,
                user_callname TEXT NOT NULL DEFAULT '',
                user_pronoun TEXT NOT NULL DEFAULT '他',
                self_pronoun TEXT NOT NULL DEFAULT '我',
                core_invariants_json TEXT NOT NULL DEFAULT '[]',
                rp_keep_core INTEGER NOT NULL DEFAULT 1,
                recency_anchor_enabled INTEGER NOT NULL DEFAULT 1,
                write_guard_enabled INTEGER NOT NULL DEFAULT 1,
                avatar_path TEXT NOT NULL DEFAULT '',
                reference_image_path TEXT NOT NULL DEFAULT '',
                reference_images_json TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS persona_revisions (
                rev_id TEXT PRIMARY KEY,
                persona_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                snapshot_json TEXT NOT NULL,
                change_reason TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'system',
                created_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_persona_revisions_pid
                ON persona_revisions(persona_id, version DESC, created_at DESC);

            CREATE TABLE IF NOT EXISTS style_rules (
                id TEXT PRIMARY KEY,
                persona_id TEXT NOT NULL,
                rule TEXT NOT NULL,
                channel TEXT NOT NULL DEFAULT 'default',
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

            CREATE TABLE IF NOT EXISTS hook_turns (
                session_id TEXT NOT NULL,
                turn_id TEXT NOT NULL,
                host TEXT NOT NULL DEFAULT 'codex',
                turn_index INTEGER NOT NULL DEFAULT 0,
                user_prompt TEXT NOT NULL DEFAULT '',
                assistant_output TEXT NOT NULL DEFAULT '',
                prompt_source TEXT NOT NULL DEFAULT 'hook_cache',
                turn_status TEXT NOT NULL DEFAULT 'pending',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                captured_at REAL,
                PRIMARY KEY (session_id, turn_id)
            );

            CREATE INDEX IF NOT EXISTS idx_hook_turns_session_status
                ON hook_turns(session_id, turn_status, updated_at DESC);

            CREATE INDEX IF NOT EXISTS idx_hook_turns_updated_at
                ON hook_turns(updated_at);

            CREATE TABLE IF NOT EXISTS distill_jobs (
                job_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                turn_id TEXT NOT NULL,
                conversation_id TEXT,
                user_prompt TEXT NOT NULL,
                assistant_output TEXT,
                status TEXT NOT NULL DEFAULT 'queued',
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 3,
                next_retry_at REAL NOT NULL,
                locked_at REAL,
                last_error TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                finished_at REAL,
                UNIQUE(session_id, turn_id)
            );

            CREATE INDEX IF NOT EXISTS idx_distill_jobs_status_retry
                ON distill_jobs(status, next_retry_at);
            """
        )
        self.conn.commit()

    def _table_columns(self, table: str) -> set[str]:
        rows = self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {str(r["name"]) for r in rows}

    def _table_exists(self, table: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (table,)
        ).fetchone()
        return row is not None

    def _migrate_schema_if_needed(self) -> None:
        with self._lock:
            cur_ver = int(self.conn.execute("PRAGMA user_version").fetchone()[0])
            persona_cols = self._table_columns("personas")
            mem_cols = self._table_columns("memories")
            style_cols = self._table_columns("style_rules")
            has_sessions = self._table_exists("session_states")
            has_revisions = self._table_exists("persona_revisions")

            needs_v2 = "archived" not in persona_cols
            needs_mem_channel = "channel" not in mem_cols
            needs_style_channel = "channel" not in style_cols
            needs_v3 = needs_mem_channel or needs_style_channel or not has_sessions
            needs_epistemic = "epistemic_type" not in mem_cols
            needs_evidence = "evidence_json" not in mem_cols
            needs_v4 = needs_epistemic or needs_evidence or not has_revisions
            needs_v5 = (
                "user_callname" not in persona_cols
                or "user_pronoun" not in persona_cols
                or "self_pronoun" not in persona_cols
            )
            needs_v6 = (
                "core_invariants_json" not in persona_cols
                or "rp_keep_core" not in persona_cols
                or "recency_anchor_enabled" not in persona_cols
                or "write_guard_enabled" not in persona_cols
            )
            session_cols = self._table_columns("session_states") if has_sessions else set()
            needs_v7 = not has_sessions or "recent_turns_json" not in session_cols
            needs_v8 = (
                "avatar_path" not in persona_cols
                or "reference_image_path" not in persona_cols
            )
            needs_v9 = "reference_images_json" not in persona_cols

            if (
                not needs_v2
                and not needs_v3
                and not needs_v4
                and not needs_v5
                and not needs_v6
                and not needs_v7
                and not needs_v8
                and not needs_v9
                and cur_ver >= SCHEMA_VERSION
            ):
                return

            has_existing_data = False
            for tbl in ("memories", "personas", "diaries", "runtime_state", "style_rules"):
                if self._table_exists(tbl) and self.conn.execute(f"SELECT 1 FROM {tbl} LIMIT 1").fetchone():
                    has_existing_data = True
                    break

            if needs_v2 or needs_v3 or needs_v4 or needs_v5 or needs_v6 or needs_v7 or needs_v8 or needs_v9:
                if has_existing_data:
                    try:
                        self.backup_to(label=f"pre_v{SCHEMA_VERSION}")
                    except Exception as exc:
                        raise RuntimeError(
                            f"Pre-migration backup failed; aborting schema migration: {exc}"
                        ) from exc
                with self.transaction():
                    if needs_v2 and "archived" not in self._table_columns("personas"):
                        self.conn.execute(
                            "ALTER TABLE personas ADD COLUMN archived INTEGER NOT NULL DEFAULT 0"
                        )
                    if "user_callname" not in self._table_columns("personas"):
                        self.conn.execute(
                            "ALTER TABLE personas ADD COLUMN user_callname TEXT NOT NULL DEFAULT ''"
                        )
                    if "user_pronoun" not in self._table_columns("personas"):
                        self.conn.execute(
                            "ALTER TABLE personas ADD COLUMN user_pronoun TEXT NOT NULL DEFAULT '他'"
                        )
                    if "self_pronoun" not in self._table_columns("personas"):
                        self.conn.execute(
                            "ALTER TABLE personas ADD COLUMN self_pronoun TEXT NOT NULL DEFAULT '我'"
                        )
                    if "core_invariants_json" not in self._table_columns("personas"):
                        self.conn.execute(
                            "ALTER TABLE personas ADD COLUMN core_invariants_json TEXT NOT NULL DEFAULT '[]'"
                        )
                    if "rp_keep_core" not in self._table_columns("personas"):
                        self.conn.execute(
                            "ALTER TABLE personas ADD COLUMN rp_keep_core INTEGER NOT NULL DEFAULT 1"
                        )
                    if "recency_anchor_enabled" not in self._table_columns("personas"):
                        self.conn.execute(
                            "ALTER TABLE personas ADD COLUMN recency_anchor_enabled INTEGER NOT NULL DEFAULT 1"
                        )
                    if "write_guard_enabled" not in self._table_columns("personas"):
                        self.conn.execute(
                            "ALTER TABLE personas ADD COLUMN write_guard_enabled INTEGER NOT NULL DEFAULT 1"
                        )
                    if "avatar_path" not in self._table_columns("personas"):
                        self.conn.execute(
                            "ALTER TABLE personas ADD COLUMN avatar_path TEXT NOT NULL DEFAULT ''"
                        )
                    if "reference_image_path" not in self._table_columns("personas"):
                        self.conn.execute(
                            "ALTER TABLE personas ADD COLUMN reference_image_path TEXT NOT NULL DEFAULT ''"
                        )
                    if "reference_images_json" not in self._table_columns("personas"):
                        self.conn.execute(
                            "ALTER TABLE personas ADD COLUMN reference_images_json TEXT NOT NULL DEFAULT '[]'"
                        )
                        # 将 v8 存量单图路径同步迁入 reference_images_json
                        rows = self.conn.execute(
                            "SELECT persona_id, reference_image_path, updated_at FROM personas WHERE reference_image_path != ''"
                        ).fetchall()
                        for r in rows:
                            migrated = [{
                                "id": "ref_legacy",
                                "path": str(r["reference_image_path"]),
                                "label": "",
                                "created_at": float(r["updated_at"] or 0.0),
                            }]
                            self.conn.execute(
                                "UPDATE personas SET reference_images_json = ? WHERE persona_id = ?",
                                (json.dumps(migrated, ensure_ascii=False), r["persona_id"]),
                            )
                    if needs_mem_channel and "channel" not in self._table_columns("memories"):
                        self.conn.execute(
                            "ALTER TABLE memories ADD COLUMN channel TEXT NOT NULL DEFAULT 'default'"
                        )
                        # 存量工作记忆归入 work_protocol；存量 persona 记忆保守归入 private_relation，绝不自动提权
                        self.conn.execute(
                            "UPDATE memories SET channel = 'work_protocol' WHERE scope = 'shared_work'"
                        )
                        self.conn.execute(
                            "UPDATE memories SET channel = 'private_relation' WHERE scope = 'persona'"
                        )
                    if needs_style_channel and "channel" not in self._table_columns("style_rules"):
                        self.conn.execute(
                            "ALTER TABLE style_rules ADD COLUMN channel TEXT NOT NULL DEFAULT 'default'"
                        )
                    if needs_epistemic and "epistemic_type" not in self._table_columns("memories"):
                        # 存量记忆无法追溯当时是用户亲述还是推断，必须诚实标为 unknown
                        self.conn.execute(
                            "ALTER TABLE memories ADD COLUMN epistemic_type TEXT NOT NULL DEFAULT 'unknown'"
                        )
                    if needs_evidence and "evidence_json" not in self._table_columns("memories"):
                        self.conn.execute(
                            "ALTER TABLE memories ADD COLUMN evidence_json TEXT NOT NULL DEFAULT '[]'"
                        )
                    self.conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_memories_channel ON memories(channel, scope, archived)"
                    )
                    self.conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_memories_epistemic ON memories(epistemic_type, archived)"
                    )
                    self.conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_style_channel ON style_rules(persona_id, channel)"
                    )
                    self.conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS session_states (
                            conversation_id TEXT PRIMARY KEY,
                            scenario TEXT NOT NULL DEFAULT 'work',
                            active_persona TEXT NOT NULL DEFAULT 'none',
                            previous_persona TEXT NOT NULL DEFAULT 'none',
                            turn_count INTEGER NOT NULL DEFAULT 0,
                            created_at REAL NOT NULL,
                            updated_at REAL NOT NULL,
                            last_seen_at REAL NOT NULL,
                            recent_turns_json TEXT NOT NULL DEFAULT '[]'
                        )
                        """
                    )
                    if "recent_turns_json" not in self._table_columns("session_states"):
                        self.conn.execute(
                            "ALTER TABLE session_states ADD COLUMN recent_turns_json TEXT NOT NULL DEFAULT '[]'"
                        )
                    self.conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_session_states_last_seen ON session_states(last_seen_at DESC)"
                    )
                    self.conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS persona_revisions (
                            rev_id TEXT PRIMARY KEY,
                            persona_id TEXT NOT NULL,
                            version INTEGER NOT NULL,
                            snapshot_json TEXT NOT NULL,
                            change_reason TEXT NOT NULL DEFAULT '',
                            source TEXT NOT NULL DEFAULT 'system',
                            created_at REAL NOT NULL
                        )
                        """
                    )
                    self.conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_persona_revisions_pid ON persona_revisions(persona_id, version DESC, created_at DESC)"
                    )
                    self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            else:
                with self.transaction():
                    self.conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_memories_channel ON memories(channel, scope, archived)"
                    )
                    self.conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_memories_epistemic ON memories(epistemic_type, archived)"
                    )
                    self.conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_style_channel ON style_rules(persona_id, channel)"
                    )
                    self.conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS session_states (
                            conversation_id TEXT PRIMARY KEY,
                            scenario TEXT NOT NULL DEFAULT 'work',
                            active_persona TEXT NOT NULL DEFAULT 'none',
                            previous_persona TEXT NOT NULL DEFAULT 'none',
                            turn_count INTEGER NOT NULL DEFAULT 0,
                            created_at REAL NOT NULL,
                            updated_at REAL NOT NULL,
                            last_seen_at REAL NOT NULL,
                            recent_turns_json TEXT NOT NULL DEFAULT '[]'
                        )
                        """
                    )
                    if "recent_turns_json" not in self._table_columns("session_states"):
                        self.conn.execute(
                            "ALTER TABLE session_states ADD COLUMN recent_turns_json TEXT NOT NULL DEFAULT '[]'"
                        )
                    self.conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_session_states_last_seen ON session_states(last_seen_at DESC)"
                    )
                    self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def backup_to(self, dest_path: Path | None = None, *, label: str = "manual") -> Path:
        """使用 SQLite 原生 backup API 生成一致性热备并做完整性校验。"""
        with self._lock:
            backups_dir = self.db_path.parent / "backups"
            if dest_path is None:
                stamp = time.strftime("%Y%m%d-%H%M%S")
                dest = backups_dir / f"anima.{label}.{stamp}-{uuid.uuid4().hex[:6]}.db"
            else:
                dest = Path(dest_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_dest = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:6]}.tmp")

            if self._tx_depth == 0:
                self.conn.commit()
            dst_conn = sqlite3.connect(str(tmp_dest), timeout=15.0)
            try:
                self.conn.backup(dst_conn)
                dst_conn.commit()
                chk = dst_conn.execute("PRAGMA integrity_check").fetchone()
                if not chk or str(chk[0]).lower() != "ok":
                    raise RuntimeError(f"Backup integrity_check failed: {chk}")
            except Exception:
                try:
                    dst_conn.close()
                except Exception:
                    pass
                if tmp_dest.exists():
                    try:
                        tmp_dest.unlink()
                    except OSError:
                        pass
                raise
            dst_conn.close()
            os.replace(str(tmp_dest), str(dest))
            return dest

    def restore_from_backup(self, backup_path: Path, *, create_safety_backup: bool = True) -> dict[str, Any]:
        """校验备份文件完整性后，原子恢复到当前数据库。"""
        src_path = Path(backup_path)
        if not src_path.exists():
            raise FileNotFoundError(f"Backup file not found: {src_path}")

        src_conn = sqlite3.connect(str(src_path), timeout=15.0)
        try:
            chk = src_conn.execute("PRAGMA integrity_check").fetchone()
            if not chk or str(chk[0]).lower() != "ok":
                raise RuntimeError(f"Backup file failed integrity_check: {chk}")
            tables = {
                str(r[0])
                for r in src_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            required = {"memories", "personas", "runtime_state", "diaries"}
            missing = sorted(required - tables)
            if missing:
                raise RuntimeError(f"Backup missing required tables: {missing}")

            with self._lock:
                if self._tx_depth > 0:
                    raise RuntimeError("Cannot restore backup inside an active transaction")
                safety_path: Path | None = None
                if create_safety_backup:
                    safety_path = self.backup_to(label="pre_restore")
                src_conn.backup(self.conn)
                self.conn.commit()
                self._configure_connection()
                self._migrate_schema_if_needed()
                mem_cnt = int(self.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
                per_cnt = int(self.conn.execute("SELECT COUNT(*) FROM personas").fetchone()[0])
                dia_cnt = int(self.conn.execute("SELECT COUNT(*) FROM diaries").fetchone()[0])
                return {
                    "ok": True,
                    "restored_from": str(src_path),
                    "safety_backup": str(safety_path) if safety_path else None,
                    "counts": {"memories": mem_cnt, "personas": per_cnt, "diaries": dia_cnt},
                }
        finally:
            src_conn.close()

    # ---------- Runtime Key-Value ----------

    def get_state(self, key: str, default: Any = None) -> Any:
        def _op() -> Any:
            row = self.conn.execute(
                "SELECT value_json FROM runtime_state WHERE key = ?", (key,)
            ).fetchone()
            if not row:
                return default
            try:
                return json.loads(row["value_json"])
            except Exception:
                return default

        return self._exec_read(_op)

    def set_state(self, key: str, value: Any) -> None:
        now = time.time()
        payload = json.dumps(value, ensure_ascii=False)

        def _op() -> None:
            self.conn.execute(
                """
                INSERT INTO runtime_state(key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, payload, now),
            )

        self._exec_write(_op)

    # ---------- Session States (Multi-Conversation Isolation) ----------

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> SessionState:
        keys = row.keys()
        raw_turns = row["recent_turns_json"] if "recent_turns_json" in keys and row["recent_turns_json"] else "[]"
        try:
            parsed_turns = json.loads(raw_turns)
            if not isinstance(parsed_turns, list):
                parsed_turns = []
        except Exception:
            parsed_turns = []
        return SessionState(
            conversation_id=row["conversation_id"],
            scenario=row["scenario"],
            active_persona=row["active_persona"],
            previous_persona=row["previous_persona"],
            turn_count=int(row["turn_count"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            last_seen_at=float(row["last_seen_at"]),
            recent_turns=[t for t in parsed_turns if isinstance(t, dict)],
        )

    def get_session_state(self, conversation_id: str) -> SessionState | None:
        cid = conversation_id.strip()
        if not cid:
            return None

        def _op() -> SessionState | None:
            row = self.conn.execute(
                "SELECT * FROM session_states WHERE conversation_id = ?", (cid,)
            ).fetchone()
            return self._row_to_session(row) if row else None

        return self._exec_read(_op)

    def _template_defaults(self, default_scenario: str = "work", default_persona: str = "none") -> tuple[str, str, str]:
        sc = self.get_state("active_scenario", default_scenario)
        if sc not in VALID_SCENARIOS:
            sc = default_scenario
        pid = str(self.get_state("active_persona", default_persona) or default_persona)
        prev = str(self.get_state("previous_persona", "none") or "none")
        return sc, pid, prev

    def touch_session(
        self,
        conversation_id: str,
        *,
        default_scenario: str = "work",
        default_persona: str = "none",
        bump_turn: bool = False,
        now: float | None = None,
    ) -> SessionState:
        cid = conversation_id.strip()
        if not cid:
            raise ValueError("conversation_id cannot be empty")
        ts = float(now) if now is not None else time.time()

        def _op() -> SessionState:
            with self.transaction():
                row = self.conn.execute(
                    "SELECT * FROM session_states WHERE conversation_id = ?", (cid,)
                ).fetchone()
                if row:
                    inc = 1 if bump_turn else 0
                    self.conn.execute(
                        "UPDATE session_states SET last_seen_at = ?, turn_count = turn_count + ? WHERE conversation_id = ?",
                        (ts, inc, cid),
                    )
                else:
                    sc, pid, prev = self._template_defaults(default_scenario, default_persona)
                    self.conn.execute(
                        """
                        INSERT INTO session_states (
                            conversation_id, scenario, active_persona, previous_persona,
                            turn_count, created_at, updated_at, last_seen_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (cid, sc, pid, prev, 1 if bump_turn else 0, ts, ts, ts),
                    )
                updated = self.conn.execute(
                    "SELECT * FROM session_states WHERE conversation_id = ?", (cid,)
                ).fetchone()
                assert updated is not None
                return self._row_to_session(updated)

        return self._exec_read(_op)

    def upsert_session_state(
        self,
        conversation_id: str,
        *,
        scenario: str | None = None,
        active_persona: str | None = None,
        default_scenario: str = "work",
        default_persona: str = "none",
        now: float | None = None,
    ) -> SessionState:
        cid = conversation_id.strip()
        if not cid:
            raise ValueError("conversation_id cannot be empty")
        if scenario is not None and scenario not in VALID_SCENARIOS:
            raise ValueError(f"Invalid scenario: {scenario}")
        ts = float(now) if now is not None else time.time()

        def _op() -> SessionState:
            with self.transaction():
                row = self.conn.execute(
                    "SELECT * FROM session_states WHERE conversation_id = ?", (cid,)
                ).fetchone()
                if row:
                    cur_sc = row["scenario"] if row["scenario"] in VALID_SCENARIOS else default_scenario
                    cur_pid = str(row["active_persona"] or default_persona)
                    cur_prev = str(row["previous_persona"] or "none")
                    new_sc = scenario if scenario is not None else cur_sc
                    if active_persona is not None and active_persona != cur_pid:
                        new_prev = cur_pid
                        new_pid = active_persona
                    else:
                        new_prev = cur_prev
                        new_pid = active_persona if active_persona is not None else cur_pid
                    self.conn.execute(
                        """
                        UPDATE session_states
                        SET scenario = ?, active_persona = ?, previous_persona = ?,
                            updated_at = ?, last_seen_at = ?
                        WHERE conversation_id = ?
                        """,
                        (new_sc, new_pid, new_prev, ts, ts, cid),
                    )
                else:
                    tmpl_sc, tmpl_pid, tmpl_prev = self._template_defaults(default_scenario, default_persona)
                    new_sc = scenario if scenario is not None else tmpl_sc
                    if active_persona is not None and active_persona != tmpl_pid:
                        new_prev = tmpl_pid
                        new_pid = active_persona
                    else:
                        new_prev = tmpl_prev
                        new_pid = active_persona if active_persona is not None else tmpl_pid
                    self.conn.execute(
                        """
                        INSERT INTO session_states (
                            conversation_id, scenario, active_persona, previous_persona,
                            turn_count, created_at, updated_at, last_seen_at
                        ) VALUES (?, ?, ?, ?, 0, ?, ?, ?)
                        """,
                        (cid, new_sc, new_pid, new_prev, ts, ts, ts),
                    )
                updated = self.conn.execute(
                    "SELECT * FROM session_states WHERE conversation_id = ?", (cid,)
                ).fetchone()
                assert updated is not None
                return self._row_to_session(updated)

        return self._exec_read(_op)

    def get_last_persona_seen_at(
        self, persona_id: str, *, exclude_conversation_id: str | None = None
    ) -> float | None:
        """查询某人设在过往其他会话中最近一次真实互动的时间戳。"""
        pid = persona_id.strip() or "none"
        ex_cid = (exclude_conversation_id or "").strip()

        def _op() -> float | None:
            if ex_cid:
                row = self.conn.execute(
                    """
                    SELECT last_seen_at AS ts
                    FROM session_states
                    WHERE active_persona = ? AND conversation_id != ?
                    ORDER BY (turn_count > 0) DESC, last_seen_at DESC
                    LIMIT 1
                    """,
                    (pid, ex_cid),
                ).fetchone()
            else:
                row = self.conn.execute(
                    """
                    SELECT last_seen_at AS ts
                    FROM session_states
                    WHERE active_persona = ?
                    ORDER BY (turn_count > 0) DESC, last_seen_at DESC
                    LIMIT 1
                    """,
                    (pid,),
                ).fetchone()
            if row and row["ts"] is not None:
                return float(row["ts"])
            return None

        return self._exec_read(_op)

    def list_active_sessions(
        self, within_seconds: float = 1800.0, now: float | None = None
    ) -> list[SessionState]:
        ts = float(now) if now is not None else time.time()
        cutoff = ts - max(0.0, float(within_seconds))

        def _op() -> list[SessionState]:
            rows = self.conn.execute(
                "SELECT * FROM session_states WHERE last_seen_at >= ? ORDER BY last_seen_at DESC",
                (cutoff,),
            ).fetchall()
            return [self._row_to_session(r) for r in rows]

        return self._exec_read(_op)

    def list_session_states(self, limit: int = 50) -> list[SessionState]:
        def _op() -> list[SessionState]:
            rows = self.conn.execute(
                "SELECT * FROM session_states ORDER BY last_seen_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_session(r) for r in rows]

        return self._exec_read(_op)

    def append_session_turn(
        self,
        conversation_id: str,
        user_text: str,
        assistant_text: str | None = None,
        *,
        max_turns: int = 2,
        default_scenario: str = "work",
        default_persona: str = "none",
        now: float | None = None,
    ) -> SessionState:
        """为指定会话追加一条轻量尾声记录（环形缓冲，仅保留最近 max_turns 轮，不进长期记忆库）。"""
        cid = conversation_id.strip()
        if not cid:
            raise ValueError("conversation_id cannot be empty")
        u_snip = _compact_turn_snippet(user_text, 160)
        a_snip = _compact_turn_snippet(assistant_text, 180)
        ts = float(now) if now is not None else time.time()
        cap = max(1, min(6, int(max_turns)))

        def _op() -> SessionState:
            with self.transaction():
                row = self.conn.execute(
                    "SELECT * FROM session_states WHERE conversation_id = ?", (cid,)
                ).fetchone()
                if row:
                    sess = self._row_to_session(row)
                    turns = list(sess.recent_turns)
                else:
                    sc, pid, prev = self._template_defaults(default_scenario, default_persona)
                    self.conn.execute(
                        """
                        INSERT INTO session_states (
                            conversation_id, scenario, active_persona, previous_persona,
                            turn_count, created_at, updated_at, last_seen_at, recent_turns_json
                        ) VALUES (?, ?, ?, ?, 0, ?, ?, ?, '[]')
                        """,
                        (cid, sc, pid, prev, ts, ts, ts),
                    )
                    turns = []
                if u_snip or a_snip:
                    entry: dict[str, Any] = {"ts": round(ts, 3), "user": u_snip}
                    if a_snip:
                        entry["assistant"] = a_snip
                    turns.append(entry)
                    turns = turns[-cap:]
                    self.conn.execute(
                        """
                        UPDATE session_states
                        SET recent_turns_json = ?, updated_at = ?, last_seen_at = ?
                        WHERE conversation_id = ?
                        """,
                        (json.dumps(turns, ensure_ascii=False), ts, ts, cid),
                    )
                updated = self.conn.execute(
                    "SELECT * FROM session_states WHERE conversation_id = ?", (cid,)
                ).fetchone()
                assert updated is not None
                return self._row_to_session(updated)

        return self._exec_read(_op)

    def get_recent_peer_session(
        self,
        scenario: str,
        active_persona: str,
        *,
        exclude_conversation_id: str | None = None,
        within_seconds: float = 43200.0,
        now: float | None = None,
    ) -> SessionState | None:
        """查找同场景、同人设下最近活跃的另一个带尾声记录的会话（用于跨窗口自动衔接）。"""
        sc = (scenario or "work").strip()
        pid = (active_persona or "none").strip() or "none"
        ex_cid = (exclude_conversation_id or "").strip()
        ts = float(now) if now is not None else time.time()
        cutoff = ts - max(0.0, float(within_seconds))

        def _op() -> SessionState | None:
            if ex_cid:
                rows = self.conn.execute(
                    """
                    SELECT * FROM session_states
                    WHERE scenario = ? AND active_persona = ?
                      AND conversation_id != ?
                      AND last_seen_at >= ?
                      AND recent_turns_json != '[]'
                    ORDER BY last_seen_at DESC
                    LIMIT 5
                    """,
                    (sc, pid, ex_cid, cutoff),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    """
                    SELECT * FROM session_states
                    WHERE scenario = ? AND active_persona = ?
                      AND last_seen_at >= ?
                      AND recent_turns_json != '[]'
                    ORDER BY last_seen_at DESC
                    LIMIT 5
                    """,
                    (sc, pid, cutoff),
                ).fetchall()
            for r in rows:
                sess = self._row_to_session(r)
                if sess.recent_turns:
                    return sess
            return None

        return self._exec_read(_op)

    # ---------- Memories ----------

    def _row_to_memory(self, row: sqlite3.Row) -> MemoryRecord:
        keys = row.keys()
        emb = None
        if row["embedding"] is not None:
            emb = np.frombuffer(row["embedding"], dtype=np.float32).copy()
        has_emb = bool(row["has_embedding"]) if "has_embedding" in keys else (emb is not None)
        channel = row["channel"] if "channel" in keys and row["channel"] else "default"
        ep_raw = row["epistemic_type"] if "epistemic_type" in keys and row["epistemic_type"] else "unknown"
        ep_type = ep_raw if ep_raw in VALID_EPISTEMIC_TYPES else "unknown"
        ev_raw = row["evidence_json"] if "evidence_json" in keys and row["evidence_json"] else "[]"
        try:
            evidence = json.loads(ev_raw)
            if not isinstance(evidence, list):
                evidence = []
        except Exception:
            evidence = []
        return MemoryRecord(
            id=row["id"],
            scope=row["scope"],
            persona_id=row["persona_id"],
            tier=row["tier"],
            text=row["text"],
            channel=channel,
            tags=json.loads(row["tags_json"] or "[]"),
            importance=float(row["importance"]),
            confidence=float(row["confidence"]),
            epistemic_type=ep_type,
            evidence=evidence,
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
            has_embedding=has_emb,
        )

    def insert_memory(
        self,
        *,
        text: str,
        scope: str = "shared_user",
        persona_id: str | None = None,
        tier: str = "long_term",
        channel: str = "default",
        tags: list[str] | None = None,
        importance: float = 0.6,
        confidence: float = 1.0,
        epistemic_type: str = "unknown",
        evidence: list[dict[str, Any]] | None = None,
        emotion_tag: str | None = None,
        source: str = "manual",
        created_at: float | None = None,
        updated_at: float | None = None,
        expires_at: float | None = None,
        embedding: np.ndarray | None = None,
        memory_id: str | None = None,
    ) -> MemoryRecord:
        if scope not in VALID_SCOPES:
            raise ValueError(f"Invalid scope: {scope}")
        if tier not in VALID_TIERS:
            raise ValueError(f"Invalid tier: {tier}")
        if channel not in VALID_CHANNELS:
            raise ValueError(f"Invalid channel: {channel}")
        if epistemic_type not in VALID_EPISTEMIC_TYPES:
            raise ValueError(f"Invalid epistemic_type: {epistemic_type}")
        if scope == "persona" and not persona_id:
            raise ValueError("persona_id is required when scope == 'persona'")

        now = time.time()
        ts = float(created_at) if created_at is not None else now
        upd_ts = float(updated_at) if updated_at is not None else (ts if created_at is not None else now)
        mid = memory_id or f"mem_{uuid.uuid4().hex[:12]}"
        emb_blob = embedding.astype(np.float32).tobytes() if embedding is not None else None
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        clean_ev = [dict(e) for e in (evidence or []) if isinstance(e, dict)]
        imp = max(0.0, min(1.0, float(importance)))
        conf = max(0.0, min(1.0, float(confidence)))

        def _op() -> MemoryRecord:
            self.conn.execute(
                """
                INSERT INTO memories (
                    id, scope, persona_id, tier, channel, text, tags_json, importance,
                    confidence, epistemic_type, evidence_json, emotion_tag, source,
                    created_at, updated_at, expires_at, archived, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    mid,
                    scope,
                    persona_id if scope == "persona" else None,
                    tier,
                    channel,
                    text.strip(),
                    json.dumps(clean_tags, ensure_ascii=False),
                    imp,
                    conf,
                    epistemic_type,
                    json.dumps(clean_ev, ensure_ascii=False),
                    emotion_tag,
                    source,
                    ts,
                    upd_ts,
                    expires_at,
                    emb_blob,
                ),
            )
            row = self.conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()
            assert row is not None
            return self._row_to_memory(row)

        return self._exec_write(_op)

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        def _op() -> MemoryRecord | None:
            row = self.conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            return self._row_to_memory(row) if row else None

        return self._exec_read(_op)

    _MEMORY_LIGHT_SELECT = (
        "id, scope, persona_id, tier, channel, text, tags_json, importance, confidence, "
        "epistemic_type, evidence_json, emotion_tag, source, created_at, updated_at, "
        "last_recalled_at, recall_count, expires_at, archived, superseded_by, "
        "NULL AS embedding, (embedding IS NOT NULL) AS has_embedding"
    )

    def list_memories(
        self,
        *,
        scopes: list[str] | None = None,
        persona_id: str | None = None,
        channels: list[str] | None = None,
        epistemic_types: list[str] | None = None,
        include_archived: bool = False,
        tier: str | None = None,
        created_from: float | None = None,
        created_before: float | None = None,
        updated_from: float | None = None,
        updated_before: float | None = None,
        offset: int = 0,
        limit: int | None = 500,
        include_embedding: bool = True,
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

        if created_from is not None:
            clauses.append("created_at >= ?")
            params.append(created_from)
        if created_before is not None:
            clauses.append("created_at < ?")
            params.append(created_before)
        if updated_from is not None:
            clauses.append("updated_at >= ?")
            params.append(updated_from)
        if updated_before is not None:
            clauses.append("updated_at < ?")
            params.append(updated_before)

        if channels is not None:
            valid_ch = [ch for ch in channels if ch in VALID_CHANNELS]
            if not valid_ch:
                return []
            placeholders = ",".join("?" for _ in valid_ch)
            clauses.append(f"channel IN ({placeholders})")
            params.extend(valid_ch)

        if epistemic_types is not None:
            valid_ep = [ep for ep in epistemic_types if ep in VALID_EPISTEMIC_TYPES]
            if not valid_ep:
                return []
            placeholders = ",".join("?" for _ in valid_ep)
            clauses.append(f"epistemic_type IN ({placeholders})")
            params.extend(valid_ep)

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
        cols = "*" if include_embedding else self._MEMORY_LIGHT_SELECT
        sql = f"SELECT {cols} FROM memories {where_sql} ORDER BY updated_at DESC"
        if limit is not None and limit > 0:
            sql += " LIMIT ?"
            params.append(limit)
            if offset > 0:
                sql += " OFFSET ?"
                params.append(offset)
        return self._exec_read(lambda: [self._row_to_memory(r) for r in self.conn.execute(sql, params).fetchall()])

    def update_embedding(self, memory_id: str, embedding: np.ndarray) -> None:
        blob = embedding.astype(np.float32).tobytes()
        self._exec_write(
            lambda: self.conn.execute("UPDATE memories SET embedding = ? WHERE id = ?", (blob, memory_id))
        )

    def mark_recalled(self, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        now = time.time()
        placeholders = ",".join("?" for _ in memory_ids)
        self._exec_write(
            lambda: self.conn.execute(
                f"UPDATE memories SET last_recalled_at = ?, recall_count = recall_count + 1 WHERE id IN ({placeholders})",
                [now, *memory_ids],
            )
        )

    def archive_memory(self, memory_id: str, superseded_by: str | None = None) -> bool:
        def _op() -> bool:
            cur = self.conn.execute(
                "UPDATE memories SET archived = 1, superseded_by = ?, updated_at = ? WHERE id = ?",
                (superseded_by, time.time(), memory_id),
            )
            return cur.rowcount > 0

        return self._exec_write(_op)

    def update_memory_scope(
        self,
        memory_id: str,
        scope: str,
        persona_id: str | None = None,
        *,
        channel: str | None = None,
    ) -> bool:
        if scope not in VALID_SCOPES:
            raise ValueError(f"Invalid scope: {scope}")
        if scope == "persona" and not persona_id:
            raise ValueError("persona_id is required when scope == 'persona'")
        if channel is not None and channel not in VALID_CHANNELS:
            raise ValueError(f"Invalid channel: {channel}")

        def _op() -> bool:
            if channel is not None:
                cur = self.conn.execute(
                    "UPDATE memories SET scope = ?, persona_id = ?, channel = ?, updated_at = ? WHERE id = ?",
                    (scope, persona_id if scope == "persona" else None, channel, time.time(), memory_id),
                )
            elif scope == "persona":
                cur = self.conn.execute(
                    """
                    UPDATE memories
                    SET scope = ?, persona_id = ?,
                        channel = CASE WHEN channel = 'work_protocol' THEN 'private_relation' ELSE channel END,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (scope, persona_id, time.time(), memory_id),
                )
            else:
                cur = self.conn.execute(
                    "UPDATE memories SET scope = ?, persona_id = ?, updated_at = ? WHERE id = ?",
                    (scope, None, time.time(), memory_id),
                )
            return cur.rowcount > 0

        return self._exec_write(_op)

    def update_memory_fields(
        self,
        memory_id: str,
        *,
        text: str | None = None,
        scope: str | None = None,
        persona_id: str | None = None,
        tier: str | None = None,
        channel: str | None = None,
        importance: float | None = None,
        confidence: float | None = None,
        epistemic_type: str | None = None,
        evidence: list[dict[str, Any]] | None = None,
        tags: list[str] | None = None,
        archived: bool | None = None,
        embedding: np.ndarray | None = None,
    ) -> MemoryRecord | None:
        def _op() -> MemoryRecord | None:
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
            new_channel = channel if channel is not None else existing.channel
            if new_channel not in VALID_CHANNELS:
                raise ValueError(f"Invalid channel: {new_channel}")
            new_ep = epistemic_type if epistemic_type is not None else existing.epistemic_type
            if new_ep not in VALID_EPISTEMIC_TYPES:
                raise ValueError(f"Invalid epistemic_type: {new_ep}")
            new_imp = max(0.0, min(1.0, float(importance))) if importance is not None else existing.importance
            new_conf = max(0.0, min(1.0, float(confidence))) if confidence is not None else existing.confidence
            new_ev = [dict(e) for e in evidence if isinstance(e, dict)] if evidence is not None else existing.evidence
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
                SET text = ?, scope = ?, persona_id = ?, tier = ?, channel = ?, importance = ?,
                    confidence = ?, epistemic_type = ?, evidence_json = ?,
                    tags_json = ?, archived = ?, updated_at = ?, embedding = ?
                WHERE id = ?
                """,
                (
                    new_text,
                    new_scope,
                    new_pid,
                    new_tier,
                    new_channel,
                    new_imp,
                    new_conf,
                    new_ep,
                    json.dumps(new_ev, ensure_ascii=False),
                    json.dumps(new_tags, ensure_ascii=False),
                    new_arch,
                    time.time(),
                    emb_blob,
                    memory_id,
                ),
            )
            return self.get_memory(memory_id)

        return self._exec_write(_op)

    def delete_memory(self, memory_id: str) -> bool:
        return self._exec_write(
            lambda: self.conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,)).rowcount > 0
        )

    def count_memories(self, include_archived: bool = False) -> dict[str, int]:
        where = "" if include_archived else "WHERE archived = 0"

        def _op() -> dict[str, int]:
            rows = self.conn.execute(
                f"SELECT scope, COUNT(*) as cnt FROM memories {where} GROUP BY scope"
            ).fetchall()
            return {r["scope"]: int(r["cnt"]) for r in rows}

        return self._exec_read(_op)

    # ---------- Personas ----------

    @staticmethod
    def _row_to_persona(row: sqlite3.Row) -> PersonaProfile:
        keys = row.keys()
        archived_val = row["archived"] if "archived" in keys else 0
        user_callname = row["user_callname"] if "user_callname" in keys and row["user_callname"] else ""
        user_pronoun = row["user_pronoun"] if "user_pronoun" in keys and row["user_pronoun"] else "他"
        self_pronoun = row["self_pronoun"] if "self_pronoun" in keys and row["self_pronoun"] else "我"
        try:
            raw_inv = json.loads(row["core_invariants_json"] or "[]") if "core_invariants_json" in keys else []
        except Exception:
            raw_inv = []
        rp_keep_core = bool(row["rp_keep_core"]) if "rp_keep_core" in keys and row["rp_keep_core"] is not None else True
        recency_anchor_enabled = (
            bool(row["recency_anchor_enabled"])
            if "recency_anchor_enabled" in keys and row["recency_anchor_enabled"] is not None
            else True
        )
        write_guard_enabled = (
            bool(row["write_guard_enabled"])
            if "write_guard_enabled" in keys and row["write_guard_enabled"] is not None
            else True
        )
        avatar_path = str(row["avatar_path"] or "") if "avatar_path" in keys else ""
        reference_image_path = (
            str(row["reference_image_path"] or "") if "reference_image_path" in keys else ""
        )
        try:
            raw_refs = (
                json.loads(row["reference_images_json"] or "[]")
                if "reference_images_json" in keys
                else []
            )
        except Exception:
            raw_refs = []
        ref_images = _normalize_reference_images(raw_refs, legacy_path=reference_image_path)
        if ref_images and not reference_image_path:
            reference_image_path = str(ref_images[0]["path"])
        return PersonaProfile(
            persona_id=row["persona_id"],
            display_name=row["display_name"],
            description=row["description"],
            prompt_text=row["prompt_text"],
            corpus=json.loads(row["corpus_json"] or "[]"),
            affect_baseline=json.loads(row["affect_baseline_json"] or "{}"),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            archived=bool(archived_val),
            user_callname=str(user_callname),
            user_pronoun=str(user_pronoun),
            self_pronoun=str(self_pronoun),
            core_invariants=_normalize_invariants(raw_inv),
            rp_keep_core=rp_keep_core,
            recency_anchor_enabled=recency_anchor_enabled,
            write_guard_enabled=write_guard_enabled,
            avatar_path=avatar_path,
            reference_image_path=reference_image_path,
            reference_images=ref_images,
        )

    def _create_persona_revision_in_tx(
        self,
        persona_id: str,
        *,
        change_reason: str = "",
        source: str = "system",
        max_keep: int = 50,
    ) -> PersonaRevision | None:
        persona = self.get_persona(persona_id, include_archived=True)
        if persona is None:
            return None
        style_rules = self.list_style_rules(persona_id)
        core_mems = self.list_memories(
            scopes=["persona"],
            persona_id=persona_id,
            tier="core",
            include_archived=False,
            limit=200,
        )
        snapshot = {
            "persona": {
                "persona_id": persona.persona_id,
                "display_name": persona.display_name,
                "description": persona.description,
                "prompt_text": persona.prompt_text,
                "corpus": persona.corpus,
                "affect_baseline": persona.affect_baseline,
                "archived": persona.archived,
                "user_callname": persona.user_callname,
                "user_pronoun": persona.user_pronoun,
                "self_pronoun": persona.self_pronoun,
                "core_invariants": list(persona.core_invariants),
                "rp_keep_core": bool(persona.rp_keep_core),
                "recency_anchor_enabled": bool(persona.recency_anchor_enabled),
                "write_guard_enabled": bool(persona.write_guard_enabled),
                "avatar_path": str(persona.avatar_path or ""),
                "reference_image_path": str(persona.reference_image_path or ""),
                "reference_images": _normalize_reference_images(
                    persona.reference_images, legacy_path=persona.reference_image_path
                ),
            },
            "style_rules": style_rules,
            "core_memories": [
                {
                    "id": m.id,
                    "text": m.text,
                    "channel": m.channel,
                    "tags": m.tags,
                    "importance": m.importance,
                    "confidence": m.confidence,
                    "epistemic_type": m.epistemic_type,
                    "evidence": m.evidence,
                    "emotion_tag": m.emotion_tag,
                    "source": m.source,
                    "created_at": m.created_at,
                }
                for m in core_mems
            ],
        }
        now = time.time()
        row_ver = self.conn.execute(
            "SELECT COALESCE(MAX(version), 0) FROM persona_revisions WHERE persona_id = ?",
            (persona_id,),
        ).fetchone()
        version = int(row_ver[0]) + 1 if row_ver else 1
        rev_id = f"rev_{uuid.uuid4().hex[:12]}"
        snap_s = json.dumps(snapshot, ensure_ascii=False)
        self.conn.execute(
            """
            INSERT INTO persona_revisions (
                rev_id, persona_id, version, snapshot_json, change_reason, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (rev_id, persona_id, version, snap_s, change_reason.strip(), source, now),
        )
        if max_keep > 0:
            self.conn.execute(
                """
                DELETE FROM persona_revisions
                WHERE persona_id = ? AND rev_id NOT IN (
                    SELECT rev_id FROM persona_revisions
                    WHERE persona_id = ?
                    ORDER BY version DESC, created_at DESC
                    LIMIT ?
                )
                """,
                (persona_id, persona_id, max_keep),
            )
        return PersonaRevision(
            rev_id=rev_id,
            persona_id=persona_id,
            version=version,
            snapshot=snapshot,
            change_reason=change_reason.strip(),
            source=source,
            created_at=now,
        )

    def create_persona_revision(
        self,
        persona_id: str,
        *,
        change_reason: str = "manual",
        source: str = "system",
    ) -> PersonaRevision | None:
        with self.transaction():
            return self._create_persona_revision_in_tx(
                persona_id, change_reason=change_reason, source=source
            )

    @staticmethod
    def _row_to_revision(row: sqlite3.Row) -> PersonaRevision:
        try:
            snap = json.loads(row["snapshot_json"] or "{}")
            if not isinstance(snap, dict):
                snap = {}
        except Exception:
            snap = {}
        return PersonaRevision(
            rev_id=row["rev_id"],
            persona_id=row["persona_id"],
            version=int(row["version"]),
            snapshot=snap,
            change_reason=row["change_reason"] or "",
            source=row["source"] or "system",
            created_at=float(row["created_at"]),
        )

    def list_persona_revisions(self, persona_id: str, limit: int = 30) -> list[PersonaRevision]:
        def _op() -> list[PersonaRevision]:
            rows = self.conn.execute(
                "SELECT * FROM persona_revisions WHERE persona_id = ? ORDER BY version DESC, created_at DESC LIMIT ?",
                (persona_id, limit),
            ).fetchall()
            return [self._row_to_revision(r) for r in rows]

        return self._exec_read(_op)

    def get_persona_revision(self, rev_id: str) -> PersonaRevision | None:
        def _op() -> PersonaRevision | None:
            row = self.conn.execute(
                "SELECT * FROM persona_revisions WHERE rev_id = ?", (rev_id,)
            ).fetchone()
            return self._row_to_revision(row) if row else None

        return self._exec_read(_op)

    def upsert_persona(
        self,
        persona: PersonaProfile,
        *,
        change_reason: str = "update",
        source: str = "upsert_persona",
        record_revision: bool = True,
    ) -> None:
        now = time.time()
        created = persona.created_at or now
        archived_int = int(bool(persona.archived))
        corpus_s = json.dumps(persona.corpus, ensure_ascii=False)
        baseline_s = json.dumps(persona.affect_baseline, ensure_ascii=False)
        invariants_s = json.dumps(_normalize_invariants(persona.core_invariants), ensure_ascii=False)
        rp_keep_int = int(bool(persona.rp_keep_core))
        recency_int = int(bool(persona.recency_anchor_enabled))
        guard_int = int(bool(persona.write_guard_enabled))
        ref_images = _normalize_reference_images(
            persona.reference_images, legacy_path=persona.reference_image_path
        )
        primary_ref = ref_images[0]["path"] if ref_images else ""
        ref_images_s = json.dumps(ref_images, ensure_ascii=False)

        with self.transaction():
            existing = self.get_persona(persona.persona_id, include_archived=True)
            if existing is not None and record_revision:
                self._create_persona_revision_in_tx(
                    persona.persona_id,
                    change_reason=change_reason,
                    source=source,
                )
            self.conn.execute(
                """
                INSERT INTO personas (
                    persona_id, display_name, description, prompt_text,
                    corpus_json, affect_baseline_json, created_at, updated_at, archived,
                    user_callname, user_pronoun, self_pronoun,
                    core_invariants_json, rp_keep_core, recency_anchor_enabled, write_guard_enabled,
                    avatar_path, reference_image_path, reference_images_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(persona_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    description = excluded.description,
                    prompt_text = excluded.prompt_text,
                    corpus_json = excluded.corpus_json,
                    affect_baseline_json = excluded.affect_baseline_json,
                    updated_at = excluded.updated_at,
                    archived = excluded.archived,
                    user_callname = excluded.user_callname,
                    user_pronoun = excluded.user_pronoun,
                    self_pronoun = excluded.self_pronoun,
                    core_invariants_json = excluded.core_invariants_json,
                    rp_keep_core = excluded.rp_keep_core,
                    recency_anchor_enabled = excluded.recency_anchor_enabled,
                    write_guard_enabled = excluded.write_guard_enabled,
                    avatar_path = excluded.avatar_path,
                    reference_image_path = excluded.reference_image_path,
                    reference_images_json = excluded.reference_images_json
                """,
                (
                    persona.persona_id,
                    persona.display_name,
                    persona.description,
                    persona.prompt_text,
                    corpus_s,
                    baseline_s,
                    created,
                    now,
                    archived_int,
                    persona.user_callname.strip(),
                    persona.user_pronoun.strip() or "他",
                    persona.self_pronoun.strip() or "我",
                    invariants_s,
                    rp_keep_int,
                    recency_int,
                    guard_int,
                    str(persona.avatar_path or "").strip(),
                    primary_ref,
                    ref_images_s,
                ),
            )

    def get_persona(self, persona_id: str, *, include_archived: bool = True) -> PersonaProfile | None:
        def _op() -> PersonaProfile | None:
            row = self.conn.execute(
                "SELECT * FROM personas WHERE persona_id = ?", (persona_id,)
            ).fetchone()
            if not row:
                return None
            prof = self._row_to_persona(row)
            if not include_archived and prof.archived:
                return None
            return prof

        return self._exec_read(_op)

    def list_personas(self, *, include_archived: bool = False) -> list[PersonaProfile]:
        where = "" if include_archived else "WHERE archived = 0"

        def _op() -> list[PersonaProfile]:
            rows = self.conn.execute(
                f"SELECT * FROM personas {where} ORDER BY persona_id"
            ).fetchall()
            return [self._row_to_persona(r) for r in rows]

        return self._exec_read(_op)

    def persona_related_counts(self, persona_id: str) -> dict[str, int]:
        def _op() -> dict[str, int]:
            mem_cnt = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE scope = 'persona' AND persona_id = ? AND archived = 0",
                    (persona_id,),
                ).fetchone()[0]
            )
            mem_all = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM memories WHERE scope = 'persona' AND persona_id = ?",
                    (persona_id,),
                ).fetchone()[0]
            )
            style_cnt = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM style_rules WHERE persona_id = ?", (persona_id,)
                ).fetchone()[0]
            )
            pin_cnt = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM corpus_pins WHERE persona_id = ?", (persona_id,)
                ).fetchone()[0]
            )
            affect_cnt = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM affect_states WHERE persona_id = ?", (persona_id,)
                ).fetchone()[0]
            )
            diary_cnt = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM diaries WHERE owner_key = ?", (persona_id,)
                ).fetchone()[0]
            )
            return {
                "active_memories": mem_cnt,
                "total_memories": mem_all,
                "style_rules": style_cnt,
                "corpus_pins": pin_cnt,
                "affect_states": affect_cnt,
                "diaries": diary_cnt,
            }

        return self._exec_read(_op)

    def archive_persona(self, persona_id: str) -> bool:
        """软归档人设：归档前拍照留痕，保留关联记忆、日记与规则，解除活跃引用。"""
        with self.transaction():
            if self.get_persona(persona_id, include_archived=True) is not None:
                self._create_persona_revision_in_tx(
                    persona_id, change_reason="pre_archive", source="archive_persona"
                )
            cur = self.conn.execute(
                "UPDATE personas SET archived = 1, updated_at = ? WHERE persona_id = ?",
                (time.time(), persona_id),
            )
            if self.get_state("active_persona") == persona_id:
                self.set_state("active_persona", "none")
            if self.get_state("previous_persona") == persona_id:
                self.set_state("previous_persona", "none")
            self.conn.execute(
                "UPDATE session_states SET active_persona = 'none' WHERE active_persona = ?",
                (persona_id,),
            )
            self.conn.execute(
                "UPDATE session_states SET previous_persona = 'none' WHERE previous_persona = ?",
                (persona_id,),
            )
            return cur.rowcount > 0

    def restore_persona(self, persona_id: str) -> bool:
        return self._exec_write(
            lambda: self.conn.execute(
                "UPDATE personas SET archived = 0, updated_at = ? WHERE persona_id = ?",
                (time.time(), persona_id),
            ).rowcount
            > 0
        )

    def rollback_persona(self, persona_id: str, rev_id: str) -> PersonaProfile:
        """回滚人设（含基本设定、风格规则与核心记忆内容）：回滚前先自动拍照当前态保证可逆。"""
        rev = self.get_persona_revision(rev_id)
        if rev is None or rev.persona_id != persona_id:
            raise ValueError(f"Revision '{rev_id}' not found for persona '{persona_id}'")
        snap = rev.snapshot
        p_data = snap.get("persona") or {}
        if not p_data.get("persona_id"):
            raise ValueError(f"Corrupt persona snapshot in revision '{rev_id}'")

        now = time.time()
        with self.transaction():
            if self.get_persona(persona_id, include_archived=True) is not None:
                self._create_persona_revision_in_tx(
                    persona_id,
                    change_reason=f"pre_rollback_to_v{rev.version}",
                    source="rollback",
                )
            self.conn.execute(
                """
                INSERT INTO personas (
                    persona_id, display_name, description, prompt_text,
                    corpus_json, affect_baseline_json, created_at, updated_at, archived,
                    user_callname, user_pronoun, self_pronoun,
                    core_invariants_json, rp_keep_core, recency_anchor_enabled, write_guard_enabled,
                    avatar_path, reference_image_path, reference_images_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(persona_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    description = excluded.description,
                    prompt_text = excluded.prompt_text,
                    corpus_json = excluded.corpus_json,
                    affect_baseline_json = excluded.affect_baseline_json,
                    updated_at = excluded.updated_at,
                    archived = 0,
                    user_callname = excluded.user_callname,
                    user_pronoun = excluded.user_pronoun,
                    self_pronoun = excluded.self_pronoun,
                    core_invariants_json = excluded.core_invariants_json,
                    rp_keep_core = excluded.rp_keep_core,
                    recency_anchor_enabled = excluded.recency_anchor_enabled,
                    write_guard_enabled = excluded.write_guard_enabled,
                    avatar_path = excluded.avatar_path,
                    reference_image_path = excluded.reference_image_path,
                    reference_images_json = excluded.reference_images_json
                """,
                (
                    persona_id,
                    str(p_data.get("display_name") or persona_id),
                    str(p_data.get("description") or ""),
                    str(p_data.get("prompt_text") or ""),
                    json.dumps(p_data.get("corpus") or [], ensure_ascii=False),
                    json.dumps(p_data.get("affect_baseline") or {}, ensure_ascii=False),
                    now,
                    now,
                    str(p_data.get("user_callname") or ""),
                    str(p_data.get("user_pronoun") or "他"),
                    str(p_data.get("self_pronoun") or "我"),
                    json.dumps(_normalize_invariants(p_data.get("core_invariants") or []), ensure_ascii=False),
                    int(bool(p_data.get("rp_keep_core", True))),
                    int(bool(p_data.get("recency_anchor_enabled", True))),
                    int(bool(p_data.get("write_guard_enabled", True))),
                    str(p_data.get("avatar_path") or "").strip(),
                    (
                        _normalize_reference_images(
                            p_data.get("reference_images"),
                            legacy_path=str(p_data.get("reference_image_path") or ""),
                        )[0]["path"]
                        if _normalize_reference_images(
                            p_data.get("reference_images"),
                            legacy_path=str(p_data.get("reference_image_path") or ""),
                        )
                        else ""
                    ),
                    json.dumps(
                        _normalize_reference_images(
                            p_data.get("reference_images"),
                            legacy_path=str(p_data.get("reference_image_path") or ""),
                        ),
                        ensure_ascii=False,
                    ),
                ),
            )

            # 恢复 style_rules
            self.conn.execute("DELETE FROM style_rules WHERE persona_id = ?", (persona_id,))
            for r in snap.get("style_rules") or []:
                rid = str(r.get("id") or f"sty_{uuid.uuid4().hex[:10]}")
                r_text = str(r.get("rule") or "").strip()
                r_ch = str(r.get("channel") or "default")
                if r_ch not in VALID_CHANNELS:
                    r_ch = "default"
                r_ts = float(r.get("created_at") or now)
                if r_text:
                    self.conn.execute(
                        "INSERT INTO style_rules(id, persona_id, rule, channel, created_at) VALUES (?, ?, ?, ?, ?)",
                        (rid, persona_id, r_text, r_ch, r_ts),
                    )

            # 恢复快照时的 core 记忆内容，并把快照后新增的 core 降为 long_term（不抹除经历）
            snap_cores = snap.get("core_memories") or []
            snap_core_ids = [str(cm.get("id")) for cm in snap_cores if cm.get("id")]
            if snap_core_ids:
                placeholders = ",".join("?" for _ in snap_core_ids)
                self.conn.execute(
                    f"""
                    UPDATE memories SET tier = 'long_term', updated_at = ?
                    WHERE scope = 'persona' AND persona_id = ? AND tier = 'core' AND id NOT IN ({placeholders})
                    """,
                    [now, persona_id, *snap_core_ids],
                )
            else:
                self.conn.execute(
                    "UPDATE memories SET tier = 'long_term', updated_at = ? WHERE scope = 'persona' AND persona_id = ? AND tier = 'core'",
                    (now, persona_id),
                )

            for cm in snap_cores:
                mid = str(cm.get("id") or f"mem_{uuid.uuid4().hex[:12]}")
                ch = str(cm.get("channel") or "private_relation")
                if ch not in VALID_CHANNELS:
                    ch = "private_relation"
                ep = str(cm.get("epistemic_type") or "unknown")
                if ep not in VALID_EPISTEMIC_TYPES:
                    ep = "unknown"
                tags_s = json.dumps(cm.get("tags") or [], ensure_ascii=False)
                ev_s = json.dumps(cm.get("evidence") or [], ensure_ascii=False)
                imp = max(0.0, min(1.0, float(cm.get("importance", 0.8))))
                conf = max(0.0, min(1.0, float(cm.get("confidence", 1.0))))
                existing_row = self.conn.execute(
                    "SELECT id FROM memories WHERE id = ?", (mid,)
                ).fetchone()
                if existing_row:
                    self.conn.execute(
                        """
                        UPDATE memories
                        SET scope = 'persona', persona_id = ?, tier = 'core', channel = ?,
                            text = ?, tags_json = ?, importance = ?, confidence = ?,
                            epistemic_type = ?, evidence_json = ?, archived = 0,
                            superseded_by = NULL, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            persona_id,
                            ch,
                            str(cm.get("text") or ""),
                            tags_s,
                            imp,
                            conf,
                            ep,
                            ev_s,
                            now,
                            mid,
                        ),
                    )
                else:
                    self.conn.execute(
                        """
                        INSERT INTO memories (
                            id, scope, persona_id, tier, channel, text, tags_json, importance,
                            confidence, epistemic_type, evidence_json, emotion_tag, source,
                            created_at, updated_at, archived
                        ) VALUES (?, 'persona', ?, 'core', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                        """,
                        (
                            mid,
                            persona_id,
                            ch,
                            str(cm.get("text") or ""),
                            tags_s,
                            imp,
                            conf,
                            ep,
                            ev_s,
                            cm.get("emotion_tag"),
                            str(cm.get("source") or "rollback"),
                            float(cm.get("created_at") or now),
                            now,
                        ),
                    )
            restored = self.get_persona(persona_id, include_archived=True)
            assert restored is not None
            return restored

    # ---------- Style Rules & Corpus Pins ----------

    def list_style_rules(
        self, persona_id: str, *, channels: list[str] | None = None
    ) -> list[dict[str, Any]]:
        if channels is not None:
            valid_ch = [ch for ch in channels if ch in VALID_CHANNELS]
            if not valid_ch:
                return []
            placeholders = ",".join("?" for _ in valid_ch)
            sql = (
                f"SELECT id, rule, channel, created_at FROM style_rules "
                f"WHERE persona_id = ? AND channel IN ({placeholders}) ORDER BY created_at ASC"
            )
            params: tuple[Any, ...] = (persona_id, *valid_ch)
        else:
            sql = "SELECT id, rule, channel, created_at FROM style_rules WHERE persona_id = ? ORDER BY created_at ASC"
            params = (persona_id,)

        return self._exec_read(lambda: [dict(r) for r in self.conn.execute(sql, params).fetchall()])

    def add_style_rule(
        self,
        persona_id: str,
        rule: str,
        replace_id: str | None = None,
        *,
        channel: str = "default",
    ) -> str:
        if channel not in VALID_CHANNELS:
            raise ValueError(f"Invalid channel: {channel}")
        now = time.time()
        clean_rule = rule.strip()

        with self.transaction():
            if self.get_persona(persona_id, include_archived=True) is not None:
                self._create_persona_revision_in_tx(
                    persona_id,
                    change_reason="pre_style_replace" if replace_id else "pre_style_add",
                    source="style_rule",
                )
            if replace_id:
                self.conn.execute(
                    "UPDATE style_rules SET rule = ?, channel = ?, created_at = ? WHERE id = ?",
                    (clean_rule, channel, now, replace_id),
                )
                return replace_id
            rid = f"sty_{uuid.uuid4().hex[:10]}"
            self.conn.execute(
                "INSERT INTO style_rules(id, persona_id, rule, channel, created_at) VALUES (?, ?, ?, ?, ?)",
                (rid, persona_id, clean_rule, channel, now),
            )
            return rid

    def list_corpus_pins(self, persona_id: str, limit: int = 12) -> list[dict[str, Any]]:
        def _op() -> list[dict[str, Any]]:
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

        return self._exec_read(_op)

    def add_corpus_pin(self, persona_id: str, user_text: str, assistant_text: str) -> str:
        pid = f"pin_{uuid.uuid4().hex[:10]}"
        self._exec_write(
            lambda: self.conn.execute(
                "INSERT INTO corpus_pins(id, persona_id, user_text, assistant_text, created_at) VALUES (?, ?, ?, ?, ?)",
                (pid, persona_id, user_text.strip(), assistant_text.strip(), time.time()),
            )
        )
        return pid

    def delete_style_rule(self, rule_id: str) -> bool:
        with self.transaction():
            row = self.conn.execute(
                "SELECT persona_id FROM style_rules WHERE id = ?", (rule_id,)
            ).fetchone()
            if row and self.get_persona(str(row["persona_id"]), include_archived=True) is not None:
                self._create_persona_revision_in_tx(
                    str(row["persona_id"]),
                    change_reason="pre_style_delete",
                    source="style_rule",
                )
            return self.conn.execute("DELETE FROM style_rules WHERE id = ?", (rule_id,)).rowcount > 0

    def delete_corpus_pin(self, pin_id: str) -> bool:
        return self._exec_write(
            lambda: self.conn.execute("DELETE FROM corpus_pins WHERE id = ?", (pin_id,)).rowcount > 0
        )

    def delete_persona(
        self,
        persona_id: str,
        *,
        confirm: bool = False,
        purge_style_and_affect: bool = False,
    ) -> bool:
        """
        删除人设卡（带保护）：
        - confirm=False 时仅软归档，保留全部关联数据；
        - confirm=True 时删除前拍照快照，然后删除 personas 行并解除活跃指针，默认保留 memories 与 diaries 不做级联抹除。
        """
        if not confirm:
            return self.archive_persona(persona_id)

        with self.transaction():
            if self.get_persona(persona_id, include_archived=True) is not None:
                self._create_persona_revision_in_tx(
                    persona_id, change_reason="pre_delete", source="delete_persona"
                )
            cur = self.conn.execute(
                "DELETE FROM personas WHERE persona_id = ?", (persona_id,)
            )
            if self.get_state("active_persona") == persona_id:
                self.set_state("active_persona", "none")
            if self.get_state("previous_persona") == persona_id:
                self.set_state("previous_persona", "none")
            self.conn.execute(
                "UPDATE session_states SET active_persona = 'none' WHERE active_persona = ?",
                (persona_id,),
            )
            self.conn.execute(
                "UPDATE session_states SET previous_persona = 'none' WHERE previous_persona = ?",
                (persona_id,),
            )
            if purge_style_and_affect:
                self.conn.execute("DELETE FROM style_rules WHERE persona_id = ?", (persona_id,))
                self.conn.execute("DELETE FROM corpus_pins WHERE persona_id = ?", (persona_id,))
                self.conn.execute("DELETE FROM affect_states WHERE persona_id = ?", (persona_id,))
            return cur.rowcount > 0

    def delete_affect_state(self, persona_id: str) -> bool:
        return self._exec_write(
            lambda: self.conn.execute("DELETE FROM affect_states WHERE persona_id = ?", (persona_id,)).rowcount > 0
        )

    # ---------- Affect States ----------

    def get_affect_raw(self, persona_id: str) -> dict[str, Any] | None:
        def _op() -> dict[str, Any] | None:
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

        return self._exec_read(_op)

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
        dims_s = json.dumps(dims, ensure_ascii=False)
        self._exec_write(
            lambda: self.conn.execute(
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
                (persona_id, dims_s, affection, guard, last_reason, ts),
            )
        )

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
        mood_s = json.dumps(mood_snapshot or {}, ensure_ascii=False)
        tags_s = json.dumps(clean_tags, ensure_ascii=False)

        def _op() -> DiaryRecord:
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
                    mood_s,
                    tags_s,
                    ts,
                    now,
                ),
            )
            row = self.conn.execute("SELECT * FROM diaries WHERE id = ?", (did,)).fetchone()
            assert row is not None
            return self._row_to_diary(row)

        return self._exec_write(_op)

    def get_diary(self, diary_id: str) -> DiaryRecord | None:
        def _op() -> DiaryRecord | None:
            row = self.conn.execute("SELECT * FROM diaries WHERE id = ?", (diary_id,)).fetchone()
            return self._row_to_diary(row) if row else None

        return self._exec_read(_op)

    def _diary_where_clause(
        self,
        *,
        owner_key: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        query: str | None = None,
    ) -> tuple[str, list[Any]]:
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
        return where_sql, params

    def count_diaries_filtered(
        self,
        *,
        owner_key: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        query: str | None = None,
    ) -> int:
        where_sql, params = self._diary_where_clause(
            owner_key=owner_key,
            date_from=date_from,
            date_to=date_to,
            query=query,
        )
        sql = f"SELECT COUNT(*) AS cnt FROM diaries {where_sql}"
        return self._exec_read(lambda: int(self.conn.execute(sql, params).fetchone()["cnt"]))

    def list_diaries(
        self,
        *,
        owner_key: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        query: str | None = None,
        offset: int = 0,
        limit: int = 200,
    ) -> list[DiaryRecord]:
        where_sql, params = self._diary_where_clause(
            owner_key=owner_key,
            date_from=date_from,
            date_to=date_to,
            query=query,
        )
        sql = f"SELECT * FROM diaries {where_sql} ORDER BY entry_date DESC, created_at DESC LIMIT ?"
        params.append(limit)
        if offset > 0:
            sql += " OFFSET ?"
            params.append(offset)
        return self._exec_read(lambda: [self._row_to_diary(r) for r in self.conn.execute(sql, params).fetchall()])

    def update_diary(
        self,
        diary_id: str,
        *,
        title: str | None = None,
        content: str | None = None,
        tags: list[str] | None = None,
        entry_date: str | None = None,
    ) -> DiaryRecord | None:
        def _op() -> DiaryRecord | None:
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
            return self.get_diary(diary_id)

        return self._exec_write(_op)

    def delete_diary(self, diary_id: str) -> bool:
        return self._exec_write(
            lambda: self.conn.execute("DELETE FROM diaries WHERE id = ?", (diary_id,)).rowcount > 0
        )

    def count_diaries(self) -> dict[str, int]:
        def _op() -> dict[str, int]:
            rows = self.conn.execute(
                "SELECT owner_key, COUNT(*) as cnt FROM diaries GROUP BY owner_key"
            ).fetchall()
            return {r["owner_key"]: int(r["cnt"]) for r in rows}

        return self._exec_read(_op)

    # ── Hook Turn & Distill Job 持久化（宿主无关，供统一生命周期与后台蒸馏使用） ──

    def record_hook_turn_start(
        self,
        session_id: str,
        turn_id: str | None,
        user_prompt: str,
        *,
        host: str = "codex",
        now: float | None = None,
    ) -> tuple[int, str]:
        """在 Turn 开始阶段落库 (session_id, turn_id) -> prompt，返回 (turn_index, turn_id)。"""
        sid = (session_id or "default").strip() or "default"
        now_ts = float(now) if now is not None else time.time()

        def _op() -> tuple[int, str]:
            row = self.conn.execute(
                "SELECT COALESCE(MAX(turn_index), -1) AS max_idx FROM hook_turns WHERE session_id = ?",
                (sid,),
            ).fetchone()
            next_idx = int(row["max_idx"]) + 1 if row is not None else 0
            tid = (turn_id or "").strip() or f"turn_{next_idx}_{uuid.uuid4().hex[:8]}"

            existing = self.conn.execute(
                "SELECT turn_index FROM hook_turns WHERE session_id = ? AND turn_id = ?",
                (sid, tid),
            ).fetchone()
            if existing is not None:
                idx = int(existing["turn_index"])
                self.conn.execute(
                    """
                    UPDATE hook_turns
                    SET user_prompt = ?, prompt_source = 'hook_cache', updated_at = ?
                    WHERE session_id = ? AND turn_id = ? AND turn_status = 'pending'
                    """,
                    (user_prompt, now_ts, sid, tid),
                )
                return idx, tid

            self.conn.execute(
                """
                INSERT INTO hook_turns (
                    session_id, turn_id, host, turn_index, user_prompt,
                    assistant_output, prompt_source, turn_status, created_at, updated_at, captured_at
                ) VALUES (?, ?, ?, ?, ?, '', 'hook_cache', 'pending', ?, ?, NULL)
                """,
                (sid, tid, host, next_idx, user_prompt, now_ts, now_ts),
            )
            return next_idx, tid

        return self._exec_write(_op)

    def get_hook_turn(self, session_id: str, turn_id: str) -> dict[str, Any] | None:
        sid = (session_id or "default").strip() or "default"
        tid = (turn_id or "").strip()
        if not tid:
            return None

        def _op() -> dict[str, Any] | None:
            row = self.conn.execute(
                "SELECT * FROM hook_turns WHERE session_id = ? AND turn_id = ?",
                (sid, tid),
            ).fetchone()
            return dict(row) if row is not None else None

        return self._exec_read(_op)

    def get_latest_pending_hook_turn(self, session_id: str) -> dict[str, Any] | None:
        sid = (session_id or "default").strip() or "default"

        def _op() -> dict[str, Any] | None:
            row = self.conn.execute(
                """
                SELECT * FROM hook_turns
                WHERE session_id = ? AND turn_status = 'pending'
                ORDER BY turn_index DESC, created_at DESC
                LIMIT 1
                """,
                (sid,),
            ).fetchone()
            return dict(row) if row is not None else None

        return self._exec_read(_op)

    def capture_hook_turn_end(
        self,
        session_id: str,
        turn_id: str | None,
        *,
        user_prompt: str,
        assistant_output: str | None = None,
        prompt_source: str = "hook_cache",
        host: str = "codex",
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """原子幂等标记 Turn 已捕获；若该 (session_id, turn_id) 已被处理过则返回 None。"""
        sid = (session_id or "default").strip() or "default"
        now_ts = float(now) if now is not None else time.time()
        asst = str(assistant_output or "")

        def _op() -> dict[str, Any] | None:
            tid = (turn_id or "").strip()
            if not tid:
                pending = self.conn.execute(
                    """
                    SELECT turn_id FROM hook_turns
                    WHERE session_id = ? AND turn_status = 'pending'
                    ORDER BY turn_index DESC, created_at DESC
                    LIMIT 1
                    """,
                    (sid,),
                ).fetchone()
                tid = str(pending["turn_id"]) if pending is not None else f"stop_{uuid.uuid4().hex[:12]}"

            existing = self.conn.execute(
                "SELECT * FROM hook_turns WHERE session_id = ? AND turn_id = ?",
                (sid, tid),
            ).fetchone()
            if existing is not None:
                if str(existing["turn_status"]) != "pending":
                    return None
                final_prompt = str(existing["user_prompt"] or "").strip() or user_prompt.strip()
                final_source = (
                    str(existing["prompt_source"] or "hook_cache")
                    if str(existing["user_prompt"] or "").strip()
                    else prompt_source
                )
                cur = self.conn.execute(
                    """
                    UPDATE hook_turns
                    SET user_prompt = ?, assistant_output = ?, prompt_source = ?,
                        turn_status = 'captured', updated_at = ?, captured_at = ?
                    WHERE session_id = ? AND turn_id = ? AND turn_status = 'pending'
                    """,
                    (final_prompt, asst, final_source, now_ts, now_ts, sid, tid),
                )
                if cur.rowcount == 0:
                    return None
                row = self.conn.execute(
                    "SELECT * FROM hook_turns WHERE session_id = ? AND turn_id = ?",
                    (sid, tid),
                ).fetchone()
                return dict(row) if row is not None else None

            row_idx = self.conn.execute(
                "SELECT COALESCE(MAX(turn_index), -1) AS max_idx FROM hook_turns WHERE session_id = ?",
                (sid,),
            ).fetchone()
            next_idx = int(row_idx["max_idx"]) + 1 if row_idx is not None else 0
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO hook_turns (
                    session_id, turn_id, host, turn_index, user_prompt,
                    assistant_output, prompt_source, turn_status, created_at, updated_at, captured_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'captured', ?, ?, ?)
                """,
                (sid, tid, host, next_idx, user_prompt.strip(), asst, prompt_source, now_ts, now_ts, now_ts),
            )
            if cur.rowcount == 0:
                return None
            row = self.conn.execute(
                "SELECT * FROM hook_turns WHERE session_id = ? AND turn_id = ?",
                (sid, tid),
            ).fetchone()
            return dict(row) if row is not None else None

        return self._exec_write(_op)

    def mark_session_ended(
        self,
        session_id: str,
        *,
        reason: str = "",
        ttl_seconds: float = 7 * 86400.0,
        now: float | None = None,
    ) -> dict[str, Any]:
        """SessionEnd：记录会话结束元数据、将遗留 pending 标为 abandoned，并按 TTL 清理过期记录（保留已处理记录）。"""
        sid = (session_id or "").strip()
        now_ts = float(now) if now is not None else time.time()
        cutoff = now_ts - max(60.0, float(ttl_seconds))

        def _op() -> dict[str, Any]:
            abandoned = 0
            if sid:
                cur = self.conn.execute(
                    """
                    UPDATE hook_turns
                    SET turn_status = 'abandoned', updated_at = ?
                    WHERE session_id = ? AND turn_status = 'pending'
                    """,
                    (now_ts, sid),
                )
                abandoned = int(cur.rowcount)
                self.conn.execute(
                    """
                    INSERT INTO runtime_state (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                    """,
                    (
                        f"session_end:{sid}",
                        json.dumps(
                            {"session_id": sid, "reason": reason, "ended_at": now_ts},
                            ensure_ascii=False,
                        ),
                        now_ts,
                    ),
                )

            pruned_turns = int(
                self.conn.execute(
                    "DELETE FROM hook_turns WHERE turn_status != 'pending' AND updated_at < ?",
                    (cutoff,),
                ).rowcount
            )
            pruned_jobs = int(
                self.conn.execute(
                    "DELETE FROM distill_jobs WHERE status IN ('done', 'dead_letter', 'skipped') AND updated_at < ?",
                    (cutoff,),
                ).rowcount
            )
            return {
                "session_id": sid,
                "abandoned_turns": abandoned,
                "pruned_turns": pruned_turns,
                "pruned_jobs": pruned_jobs,
            }

        return self._exec_write(_op)

    def enqueue_distill_job(
        self,
        session_id: str,
        turn_id: str,
        *,
        conversation_id: str | None,
        user_prompt: str,
        assistant_output: str | None = None,
        max_attempts: int = 3,
        now: float | None = None,
    ) -> str | None:
        """幂等持久化蒸馏任务；若该 (session_id, turn_id) 已入队则返回 None。"""
        sid = (session_id or "default").strip() or "default"
        tid = (turn_id or "").strip() or f"turn_{uuid.uuid4().hex[:12]}"
        now_ts = float(now) if now is not None else time.time()
        job_id = f"dj_{uuid.uuid4().hex[:16]}"

        def _op() -> str | None:
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO distill_jobs (
                    job_id, session_id, turn_id, conversation_id,
                    user_prompt, assistant_output, status, attempts,
                    max_attempts, next_retry_at, locked_at, last_error,
                    created_at, updated_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'queued', 0, ?, ?, NULL, '', ?, ?, NULL)
                """,
                (
                    job_id,
                    sid,
                    tid,
                    conversation_id,
                    user_prompt,
                    assistant_output,
                    max(1, int(max_attempts)),
                    now_ts,
                    now_ts,
                    now_ts,
                ),
            )
            return job_id if cur.rowcount > 0 else None

        return self._exec_write(_op)

    def recover_stale_distill_jobs(
        self,
        *,
        lease_seconds: float = 300.0,
        now: float | None = None,
    ) -> int:
        """回收因进程异常终止卡在 running 状态的僵尸蒸馏任务。"""
        now_ts = float(now) if now is not None else time.time()
        stale_before = now_ts - max(30.0, float(lease_seconds))

        def _op() -> int:
            dead = self.conn.execute(
                """
                UPDATE distill_jobs
                SET status = 'dead_letter', locked_at = NULL,
                    last_error = CASE WHEN last_error = '' THEN 'worker lease expired' ELSE last_error END,
                    updated_at = ?, finished_at = ?
                WHERE status = 'running' AND locked_at IS NOT NULL AND locked_at < ? AND attempts >= max_attempts
                """,
                (now_ts, now_ts, stale_before),
            ).rowcount
            requeued = self.conn.execute(
                """
                UPDATE distill_jobs
                SET status = 'failed', locked_at = NULL, next_retry_at = ?,
                    last_error = CASE WHEN last_error = '' THEN 'worker lease expired' ELSE last_error END,
                    updated_at = ?
                WHERE status = 'running' AND locked_at IS NOT NULL AND locked_at < ? AND attempts < max_attempts
                """,
                (now_ts, now_ts, stale_before),
            ).rowcount
            return int(dead) + int(requeued)

        return self._exec_write(_op)

    def claim_next_distill_job(
        self,
        *,
        job_id: str | None = None,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """原子抢占一条到期的蒸馏任务置为 running。"""
        now_ts = float(now) if now is not None else time.time()

        def _op() -> dict[str, Any] | None:
            if job_id:
                row = self.conn.execute(
                    """
                    SELECT * FROM distill_jobs
                    WHERE job_id = ? AND status IN ('queued', 'failed') AND next_retry_at <= ?
                    """,
                    (job_id, now_ts),
                ).fetchone()
            else:
                row = self.conn.execute(
                    """
                    SELECT * FROM distill_jobs
                    WHERE status IN ('queued', 'failed') AND next_retry_at <= ?
                    ORDER BY created_at ASC
                    LIMIT 1
                    """,
                    (now_ts,),
                ).fetchone()
            if row is None:
                return None
            target_id = str(row["job_id"])
            cur = self.conn.execute(
                """
                UPDATE distill_jobs
                SET status = 'running', attempts = attempts + 1, locked_at = ?, updated_at = ?
                WHERE job_id = ? AND status IN ('queued', 'failed')
                """,
                (now_ts, now_ts, target_id),
            )
            if cur.rowcount == 0:
                return None
            claimed = self.conn.execute(
                "SELECT * FROM distill_jobs WHERE job_id = ?",
                (target_id,),
            ).fetchone()
            return dict(claimed) if claimed is not None else None

        return self._exec_write(_op)

    def finish_distill_job(
        self,
        job_id: str,
        *,
        ok: bool,
        error: str = "",
        now: float | None = None,
    ) -> str:
        """回写蒸馏任务终态或指数退避重试计划，返回更新后的 status。"""
        now_ts = float(now) if now is not None else time.time()
        backoff_schedule = (60.0, 300.0, 900.0)

        def _op() -> str:
            row = self.conn.execute(
                "SELECT attempts, max_attempts FROM distill_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                return "missing"
            if ok:
                self.conn.execute(
                    """
                    UPDATE distill_jobs
                    SET status = 'done', locked_at = NULL, last_error = '',
                        updated_at = ?, finished_at = ?
                    WHERE job_id = ?
                    """,
                    (now_ts, now_ts, job_id),
                )
                return "done"
            attempts = int(row["attempts"])
            max_attempts = int(row["max_attempts"])
            err_text = (error or "unknown error")[:500]
            if attempts >= max_attempts:
                self.conn.execute(
                    """
                    UPDATE distill_jobs
                    SET status = 'dead_letter', locked_at = NULL, last_error = ?,
                        updated_at = ?, finished_at = ?
                    WHERE job_id = ?
                    """,
                    (err_text, now_ts, now_ts, job_id),
                )
                return "dead_letter"
            delay = backoff_schedule[min(max(0, attempts - 1), len(backoff_schedule) - 1)]
            self.conn.execute(
                """
                UPDATE distill_jobs
                SET status = 'failed', locked_at = NULL, next_retry_at = ?,
                    last_error = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (now_ts + delay, err_text, now_ts, job_id),
            )
            return "failed"

        return self._exec_write(_op)

    def has_due_distill_jobs(self, *, now: float | None = None) -> bool:
        now_ts = float(now) if now is not None else time.time()

        def _op() -> bool:
            row = self.conn.execute(
                "SELECT 1 FROM distill_jobs WHERE status IN ('queued', 'failed') AND next_retry_at <= ? LIMIT 1",
                (now_ts,),
            ).fetchone()
            return row is not None

        return self._exec_read(_op)

    def get_distill_job(self, job_id: str) -> dict[str, Any] | None:
        def _op() -> dict[str, Any] | None:
            row = self.conn.execute(
                "SELECT * FROM distill_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            return dict(row) if row is not None else None

        return self._exec_read(_op)
