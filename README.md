# Anima Core

English | [简体中文](README_zh.md)

**A dual-scope memory, hybrid local retrieval, narrative affect, and dual-mode persona engine for AI agents.**

Anima Core bridges the gap between **engineering assistants** (who need strict technical memory, low token overhead, and zero roleplay noise) and **companion/roleplay personas** (who need per-character memory isolation, organic mood continuity, and narrative diaries) — in one lightweight, local-first core.

> **Current Host Support**:
> - **Antigravity**: Production-ready native plugin (MCP Server + Lifecycle Hooks + Native MCP App Workbench + Local HTTP Web UI).
> - **OpenAI Codex (CLI / Desktop)**: Supported (portable public plugin bundle `codex-plugin/` with MCP + Skill for marketplace distribution, plus local enhanced hooks installer `anima-core install codex` supporting `SessionStart` / `UserPromptSubmit` / `Stop` / `SessionEnd` with isolated data directories).
> - **Anthropic Claude Code (CLI / Desktop Code)**: Supported (full plugin bundle `claude-plugin/` with MCP + 4-stage lifecycle Hooks + Skill, native `/plugin install` marketplace support, and idempotent `anima-core install claude-code` installer).
> - **DeepSeek Harness (`dsh`)**: Supported (`dsh-plugin` Cordis adapter + persistent `anima-core bridge` NDJSON stdio worker + `--data-dir` / `ANIMA_DATA_DIR` multi-agent isolation; see [dsh-plugin/README.md](dsh-plugin/README.md)).

---

## Key Features

- **3-Mode Scenario & Channel Isolation (`work` / `daily` / `rp`)**
  - **`work` (Dual-Mode + Hard Channel Filter)**: Run either as a pure engineering assistant (`persona=none`), or keep your active persona **on-duty** — dropping brackets, cuteness, and idle chatter while keeping her/his judgment baseline. Both `SessionStart` core injection and `hybrid_recall` hard-filter `persona` memories to `channel='work_protocol'` only, keeping private relational memories strictly invisible in work mode.
  - **`daily`**: Active `persona` memories (weighted `1.15`) + strictly objective `shared_user` background (`0.90`).
  - **`rp`**: Strict character sandbox — reads **only** the active character's `persona` memories; brand-new characters start completely clean.
  - **Multi-Session Hook Isolation & Time/Gap Awareness**: Lifecycle hooks bind each chat window independently via `session_states` keyed by `conversationId`; global `runtime_state` serves only as the template for new sessions. `PreInvocation` headers also inject local time and one-shot per-persona hiatus cues (`距上次=...` when gap >= `gap_hint_hours`, default `2.0h`).
  - **Anti-Pollution Guard**: Prevents saving first-person relational statements into shared user/work pools.
- **Epistemic Credibility & Cognitive Lineage**:
  - Distinguishes `stated`, `agreement`, `inference`, `belief`, and `unknown` (legacy records stay honestly marked `unknown`).
  - Blocks unverified `inference` from entering `tier='core'`, factors credibility into RRF ranking, labels uncertainty in prompt injection (`[推测·待核实]`, `[早期记录·来源未知]`), detects polarity-flip conflicts instead of silently deduplicating them, and supports `promote_to_belief` + `lineage` / `candidates` inspection.
- **Persona Snapshots, Configurable Core Invariants & Safe Local Web UI**:
  - **Configurable Read-Only Core Invariants (4-Layer Drift Guard, Mechanism-Neutral)**: Each persona can optionally define `core_invariants` (empty = unpinned), paired with `rp_keep_core` (adds `〔戏中戏契约〕` meta-framing in `rp` so the character acts without losing its underlying principles, or set `false` for pure immersion), `recency_anchor_enabled` (appends a compact one-line `[内核锚点: ...]` at the end of turn context), and `write_guard_enabled` (symmetrically blocks `style_rules` or `persona` memories that directly negate configured invariants).
  - Automatically snapshots persona profile (including invariants & flags), `style_rules`, and `core` memory contents into `persona_revisions` before updates, style changes, archive/delete, or rollbacks — supporting one-click reversible rollback.
  - `delete_persona` defaults to soft-archiving (never cascade-deleting memories or diaries), enforces SQLite `RLock` + `busy_timeout` + pre-migration native hot backups, and protects the standalone HTTP Web UI with `Host`/`Origin` checks, `MAX_BODY_BYTES`, and per-server `X-Anima-Token`.
- **Zero-API Local Hybrid Retrieval**: Improved Chinese/English BM25 (filtering out stray single-character unigram collisions) + quantized local ONNX embeddings (defaults to `Xenova/bge-small-zh-v1.5`, 512-dim; English/multilingual users can set `ANIMA_EMBEDDING_REPO=Xenova/bge-small-en-v1.5` or `BAAI/bge-m3`) + Reciprocal Rank Fusion (RRF) with dual/solo vector thresholds (`0.36` / `0.42`), relative top-score tail pruning (`0.50`), and `episodic` 30-day decay. Automatically falls back to pure BM25 in milliseconds if no model is cached.
- **Number-Free Narrative Affect**: Tracks 8 Plutchik emotions + `affection` & `guard` in SQLite for visualization and background time digestion, while injecting **pure natural-language inner mood notes** (`【此刻心境】`, zero decimals or stat names) so the LLM never acts mechanically off numbers.
- **SQLite + Markdown Dual-Write Diaries & Work Notes Split**: Fragmented technical facts and `work_protocol` agreements stay in SQLite (`shared_work`) for hybrid recall, while character diaries and `work` devlogs dual-write to daily `.md` files (`.anima-core/diaries/<owner_key>/YYYY-MM-DD.md`). Character diaries capture mood snapshots as **number-free natural-language prose** in both `.md` files and MCP `mood_summary` responses so raw numbers never leak back to the LLM.
- **Dual-Transport Visual Workbench**: Zero-build single-file HTML UI (with instant Chinese / English switching) running both inside **Antigravity's native side pane / sidebar (MCP App)** and as a **standalone local HTTP Web UI**, automatically following the active session persona across the Persona and Affect panels, with backend pagination & date-range filtering for both memories and diaries, memory sorting, tag clouds, grouped collapsible views, recall score debugging, persona editing (including 1:1 avatar cropping, multi-image reference galleries stored locally on disk, and on-demand `SessionStart` path indexing), and affect sliders.
- **3 Starter Persona Presets**: Fresh installs include `aria-mentor` (core invariants demo), `momo-daily` (core invariants + `rp_keep_core=true`), and `nox-chronicle` (`core_invariants=[]`, `rp_keep_core=false` pure-immersion RP) so new users can test `work` / `daily` / `rp` transitions immediately.

---

## Quick Start

### Option A: Install as an Antigravity Plugin (Recommended)

Requires [`uv`](https://docs.astral.sh/uv/) (`uvx` in your `PATH`) and Python 3.11+:

```bash
agy plugin install https://github.com/Seranalover/anima-core
```

> **First-run tip**: The very first `uvx` launch downloads `anima-core-engine` from PyPI and its Python dependencies (~20–30s depending on network). You can pre-warm the `uv` cache once right after installing so hooks start instantaneously from turn 1:
> ```bash
> uvx --from anima-core-engine anima-core --help
> ```

Data is stored under `~/.anima-core` by default (override via `ANIMA_DATA_DIR`). To open the standalone Workbench UI anytime:

```bash
uvx --from anima-core-engine anima-core ui
```

### Option B: Standalone PyPI Package (MCP / Bridge / CLI for Any Host)

For other MCP-compatible hosts (DSH, Codex, Claude Code, custom agents) or standalone CLI usage:

```bash
pip install anima-core-engine
# or install as a global CLI tool via uv:
uv tool install anima-core-engine
```

Then run `anima-core mcp`, `anima-core ui`, `anima-core bridge`, or `anima-core install codex` (add `--data-dir <path>` to isolate per-host data).

### Option C: Install for OpenAI Codex (CLI / Desktop)

Two complementary distributions share the same `anima-core-engine` core with isolated per-host data directories:

1. **Local Enhanced Setup (MCP + 4-stage Lifecycle Hooks + `AGENTS.md`)**:
   ```bash
   # Idempotently merge MCP, hooks.json, and AGENTS.md via PyPI / uvx:
   uvx --from anima-core-engine anima-core install codex --data-dir ~/.anima-core-codex

   # Or install from a local source checkout (supports --uninstall):
   .venv/Scripts/python scripts/install_codex.py --scope user --mode python --data-dir ~/.anima-core-codex
   ```
   > On first launch in Codex, approve the hooks via `/hooks`. Prefer `#animacore work|daily|rp` for mode shortcuts (to avoid colliding with Codex's built-in `/` slash commands). Ask Codex to "Open the Anima Core Workbench" to launch the browser Workbench automatically (default port `8767`), or run `anima-core ui --data-dir ~/.anima-core-codex`.
2. **Public Marketplace Bundle (Hook-Free & Portable)**:
   - Install directly from this repository using Codex's native plugin commands ([codex-plugin/](codex-plugin/) + [.agents/plugins/marketplace.json](.agents/plugins/marketplace.json); executable local hooks are intentionally omitted for CLI / Desktop / Cloud portability):
     ```bash
     codex plugin marketplace add Seranalover/anima-core --ref main
     codex plugin add anima-core@anima-core-marketplace
     ```

### Option D: Install for Anthropic Claude Code (CLI / Desktop Code)

Choose either the one-step marketplace plugin or the local isolated installer (default Workbench port `8768`, isolated from Antigravity `8765`, DSH `8766`, and Codex `8767`):

1. **One-Step Plugin Install (Recommended — bundles MCP + 4-stage Hooks + Skill)**:
   ```bash
   # Inside a Claude Code session (Claude Code 2.1.275+):
   /plugin install anima-core --marketplace Seranalover/anima-core
   ```
2. **Local Isolated Installer (custom `--data-dir` or local source checkout)**:
   ```bash
   # Idempotently configure ~/.claude/settings.json, MCP, and CLAUDE.md via PyPI / uvx:
   uvx --from anima-core-engine anima-core install claude-code --data-dir ~/.anima-core-claude

   # Or install from a local source checkout (normalizes POSIX paths for Windows Git Bash hooks; supports --uninstall):
   .venv/Scripts/python scripts/install_claude.py --scope user --mode python --data-dir ~/.anima-core-claude
   ```
   > Use `#animacore work|daily|rp` for quick scenario switches, and say `"Open the Anima Core Workbench"` to auto-launch the browser Workbench (in Claude Desktop, switch to the **Code** tab or run the `claude` CLI).

### Option E: Local Source Setup (Python 3.11+)

```bash
git clone https://github.com/Seranalover/anima-core.git
cd anima-core
python scripts/setup.py
```

`setup.py` automatically:
1. Creates an isolated `.venv` (pinning `onnxruntime==1.20.1` on Windows to avoid global DLL conflicts);
2. Downloads and smoke-tests the quantized local ONNX model (pass `--skip-model` for BM25-only zero-download mode);
3. Seeds the 3 starter personas if your database is empty (pass `--no-presets` to skip);
4. Installs the Antigravity plugin to `~/.gemini/config/plugins/anima-core` and runs the unit test suite.

Open a new Antigravity conversation (or restart the MCP server) and open **Anima Core** from the side pane `+` menu or left sidebar — or launch the standalone browser console:

```bash
.venv/Scripts/python scripts/serve_ui.py --open   # Linux/macOS: .venv/bin/python
```

---

## 30-Second Low-Interruption Setup

Anima Core minimizes confirmation popups out of the box:
1. **6 Cohesive Tools**: All everyday reads and non-destructive writes are consolidated into **`anima_query`** (supporting `detail="index"` compact summaries and `mode="detail"` on-demand expansion) and **`anima_save`**. Click **Always Allow** once on each (or add them under *Settings → Permission Grants*), while keeping **`anima_forget`** and **`anima_upsert_persona`** protected.
2. **5-Mode Adaptive Extraction & Async `Stop` Hook Distillation**: Configurable via `distill_mode` (`auto` | `host` | `local` | `api` | `off`, with one-click presets in the Workbench Overview tab for DeepSeek, Gemini API, OpenAI, Qwen, Kimi, SiliconFlow, OpenRouter, Ollama, and LM Studio). After a free L0 gate (which also passes context-backed short confirmations), `auto` dispatches non-blocking background distillation to local or cloud OpenAI-compatible APIs (`ADD`/`UPDATE`/`NOOP` with verbatim quote verification, strict attribution/agreement downgrades, optional `ttl_days`, and read-only `core` dedup) and gracefully falls back to hardened L0 capture when offline; `host` delegates directly to the main chat model.
3. **Sleep Cycle Consolidation & Dual-Channel Approval**: Low-frequency batch reflection gated by backlog (`>=18h` + `>=6` episodic memories) or overnight idle (`>=8h` + `>=2` episodic memories) with a `12h` global cooldown and `600s` lock-owner guard. Runs solely on cloud APIs or the `host` model (never 4B local models), consolidating `belief` records, short-TTL `dream_thought` cues (surfaced on `SessionStart` inside isolation bounds), and reflection diaries while queuing high-sensitivity updates for approval in chat (`anima_save(kind="dream_decision")`) or the Workbench.
4. **Hook Mode Shortcuts**: Type `/animacore work`, `/animacore work none`, `/animacore daily <persona_id>`, or `/animacore rp <persona_id>` (or `#animacore ...` in Codex) to switch only the current session with zero permission prompts.
5. **Non-Blocking Update Check & One-Click Upgrade**: Opening the Workbench checks PyPI (`anima-core-engine`) at most once every 24 hours in the background (cached in your OS user cache directory, never inside `dataDir`, with a one-click upgrade button in **Overview → Local Data & Maintenance**). You can disable update checks anytime in the Workbench or by setting `ANIMA_UPDATE_CHECK=0`.

---

## Known Limitations & Roadmap

- **Antigravity MCP Stdio session context**: Lifecycle hooks receive trusted `conversationId` from the host, but Antigravity's stdio `tools/call` protocol does not include `conversationId` automatically. Single-window usage routes seamlessly; when >=2 sessions are active concurrently without an explicit `conversation_id`, reads/writes guard against crosstalk by blocking with `CONCURRENT_SESSIONS_AMBIGUOUS` (and `UNKNOWN_CONVERSATION_ID` rejects hallucinated IDs).
- **Zero-LLM L2 assistance**: `find_consolidation_candidates` surfaces `episodic` clusters and polarity-conflict pairs locally via vectors/bigrams, leaving final `belief` synthesis and `supersede` confirmation to the active chat model or workbench user.
- **Roadmap**:
  - [x] Multi-session isolation (`session_states`), hard `work_protocol` channel filtering & SQLite hot backups
  - [x] Epistemic credibility labels, persona revision rollback & cognitive lineage
  - [x] 5-mode adaptive async distillation (Ollama/LM Studio/API/`host`/L0 fallback) & `anima_query` progressive disclosure
  - [x] Backlog/overnight Sleep Cycle memory consolidation, short-TTL thoughts & dual-channel proposal approval
  - [x] DeepSeek Harness (`dsh`) Cordis plugin adapter ([dsh-plugin/README.md](dsh-plugin/README.md)) & `--data-dir` multi-agent isolation
  - [x] OpenAI Codex (CLI / Desktop) adapter: unified lifecycle orchestrator, SQLite `hook_turns` & `distill_jobs` persistence, portable `codex-plugin/` bundle, and idempotent `anima-core install codex` installer
  - [x] Anthropic Claude Code (CLI / Desktop Code) adapter: full `claude-plugin/` bundle with 4-stage hooks, `.claude-plugin/marketplace.json`, idempotent `anima-core install claude-code` installer, and bilingual on-demand browser Workbench

---

## Documentation

- Full Architecture, Schema & Formulas: [docs/SYSTEM.md](docs/SYSTEM.md)
- Optional read-only migration from DSH (`lume` / `dsh-fish-memory` / `dsh-feiyu-mood`):
  ```bash
  .venv/Scripts/python scripts/import_dsh_readonly.py
  ```

## License

[MIT](LICENSE)
