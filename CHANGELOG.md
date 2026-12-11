# Changelog

## Unreleased

### Fixed & Improved
- **Workbench Diary JSON Serialization**: Convert `md_path` (`pathlib.Path`) to `str` in `write_diary` and `update_diary` workbench responses, fixing `Object of type WindowsPath is not JSON serializable` on Windows when saving or editing diaries.
- **Unified `Stop` Hook L0 Capture Across Scopes**:
  - Aligned `shared_user` and `shared_work` heuristic captures with `persona` using uniform `{speaker}说：「...」` attribution instead of brittle pronoun rewriting or bare clauses.
  - Tightened `Stop` hook guards to filter prompt-injection/memory-wipe test commands (`_COMMAND_OR_INJECTION_RE`) and mid-sentence rhetorical questions, and restricted `shared_user` auto-capture to explicit user preference/fact patterns.

## v0.2.0 (2026-12-11)

First public GitHub release of **Anima Core** (V2 Core, SQLite Schema v5).

### Highlights
- **3-Mode Scenario & Channel Isolation (`work` / `daily` / `rp`)**:
  - `work` supports both pure engineering mode (`persona=none`) and on-duty persona mode, hard-filtering `SessionStart` core injection, `hybrid_recall`, and `style_rules` to `channel='work_protocol'`.
  - `daily` reads active `persona` + objective `shared_user`; `rp` strictly sandboxes to the active character's `persona` scope.
  - Per-window `session_states` keyed by `conversationId`, plus `/animacore work|daily|rp` hook shortcuts.
- **Epistemic Credibility & Cognitive Lineage**:
  - Tracks `stated`, `agreement`, `inference`, `belief`, and `unknown`; blocks unverified `inference` from entering `tier='core'`.
  - Polarity-flip conflict detection (`conflict_candidate`), local L2 clustering (`candidates`), `promote_to_belief`, and `lineage` tracing.
- **Local Zero-API Hybrid Retrieval**:
  - Bilingual Chinese/English BM25 + local quantized ONNX embeddings (`Xenova/bge-small-zh-v1.5`, 512-dim) with RRF + freshness/credibility weighting, and instant BM25 fallback.
- **Number-Free Narrative Affect & Dual-Write Diaries**:
  - 10-dim affect state machine (8 Plutchik emotions + `affection` & `guard`) with half-life baseline decay and cross-inhibition.
  - Translates mood into pure natural-language prose (`【此刻心境】` in turn context, `mood_summary` in Markdown diaries & MCP diary responses) without exposing raw numbers to the LLM.
  - SQLite + Markdown dual-write diaries isolated per persona or `work` devlogs (`.anima-core/diaries/<owner_key>/YYYY-MM-DD.md`), while fragmented technical facts stay in `shared_work` SQLite.
- **Safety, Snapshots & Bilingual Dual-Transport Workbench**:
  - SQLite WAL + `RLock` + `busy_timeout` + pre-migration native `backup()` hot backups; soft-archive persona deletion + `persona_revisions` full rollback.
  - Single-file HTML Workbench (MCP App + standalone local HTTP UI with `Host`/`Origin`/`X-Anima-Token` guards), bilingual ZH/EN switcher, and automatic active-persona following across Persona and Affect tabs.

### Known Notes
- On Windows, `scripts/setup.py` pins `onnxruntime==1.20.1` inside `.venv` to avoid global DLL conflicts.
- Antigravity stdio `tools/call` does not include `conversationId` automatically; single-session usage routes automatically, while `>=2` concurrent active sessions require passing `conversation_id` to prevent crosstalk.
- DeepSeek Harness (`dsh`) Cordis adapter is planned for a future release.
