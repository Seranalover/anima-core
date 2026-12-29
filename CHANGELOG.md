# Changelog

## v0.6.4 (2026-12-30)

### Fixed
- **Codex Desktop Escaped Mode Commands (`anima_core/hooks/lifecycle.py`)**:
  - Accepted a single leading `\#` prefix for Codex `UserPromptSubmit` mode-switch commands (e.g. `\#animacore rp ...`) while keeping mid-sentence `\#`, double-escaped `\\#`, and non-Codex hosts rejected, and preserving the original prompt text in `hook_turns`.
- **Workbench Update Card & MCP App Image Handling (`anima_core/ui/workbench.html`)**:
  - Promoted `#ov-update-box` to a standalone Overview card and removed obsolete `.update-box` styling.
  - Switched `isHttpWebUi()` from protocol sniffing to `state.transport === "http"` so embedded MCP App frames use the RPC image endpoints reliably.
  - Updated `loadHtmlImageFromFile()` to decode via `data URL` + `img.decode()` outside HTTP mode (avoiding `blob:` URL restrictions in MCP App iframes) while revoking temporary object URLs in `finally`.

## dsh-plugin v0.1.4 (2026-12-30)

### Fixed
- **One-Click Upgrade Target Forwarding & Version Gate (`dsh-plugin/lib/client.js`, `dsh-plugin/lib/index.js`, `dsh-plugin/lib/runtime.js`)**:
  - Forwarded `targetVersion` from the embedded Workbench's `anima-request-upgrade` message (with `ev.source === frame.contentWindow` verification) to the `/anima-workbench` `upgradeEngine` RPC instead of silently dropping it.
  - Validated `targetVersion` as strict semver below `TARGET_ENGINE_MAX_EXCLUSIVE` (`<0.7.0`), stripped any leading `v`, and installed the requested version explicitly (`anima-core-engine==<ver>`) while keeping downgrade protection intact.
  - Bumped the recommended baseline `TARGET_ENGINE_VERSION` from `0.6.2` to `0.6.3` (`TARGET_ENGINE_SPEC = "anima-core-engine>=0.6.3,<0.7"`).
  - Fixed misleading success messaging when `alreadyUpToDate` is returned without an actual upgrade (shows an info notice instead of telling users to restart or reloading the iframe), and wrapped the banner button `onClick` so React events are never passed as `targetVersion`.
  - Added regression tests covering explicit `targetVersion` upgrades beyond the baseline, downgrade refusal, and RPC version validation (`dsh-plugin/test/runtime.test.mjs`, `dsh-plugin/test/plugin.test.mjs`).

## v0.6.3 (2026-12-29)

### Added

- Added an Anima Core entry to the Codex Desktop sidebar and registered a conversation panel entrypoint. Both reuse the existing Workbench. The browser fallback remains available on clients without MCP Apps support.

### Fixed

- Scoped Codex transcript fallback to the current turn and prioritized explicit user-message events. Workspace context such as `AGENTS.md`, `<INSTRUCTIONS>`, and `<environment_context>` (filtered per content block with leading whitespace trimmed) and tool outputs no longer become captured user messages.
- Required explicit `turn_id` attribution when a Codex transcript is truncated (`>128 KB`) or lacks a visible turn boundary, restored `host="generic"` as the default for `extract_latest_messages_from_transcript_file`, and skipped turns without a recoverable user message.

## dsh-plugin v0.1.3 (2026-12-25)

### Added & Improved
- **Managed Venv One-Click Upgrade & Update Banner (`dsh-plugin/lib/runtime.js`, `dsh-plugin/lib/bridge-client.js`, `dsh-plugin/lib/index.js`, `dsh-plugin/lib/client.js`)**:
  - Kept `MIN_ENGINE_SPEC = "anima-core-engine>=0.4.1"` intact and introduced a separate protocol-capped `TARGET_ENGINE_SPEC = "anima-core-engine>=0.6.2,<0.7"` with opt-in `autoUpgradeEngine` (default `false`).
  - Replaced separate import/version checks with a single-subprocess `probeEngineRuntime` probe and added `upgradeManagedVenv` featuring short `bootstrap.lock` waits (10s) with post-lock version re-check, configurable short install timeouts (90s), 24h failure cooldown (stored in the independent OS user cache directory, auto mode only), post-install import/version verification, automatic rollback on partial-install breakage, explicit error + recovery guidance if rollback also fails, and strict read-only protection for custom `pythonPath`.
  - Exposed `/anima-workbench` RPC endpoints `getUpdateStatus` and `upgradeEngine` (stopping the bridge child process before upgrading to release Windows file handles, then restarting it) and added a native one-click upgrade banner in `client.js` (also handling `anima-request-upgrade` messages from the embedded Workbench).
  - Expanded `dsh-plugin/test/runtime.test.mjs` (14 isolated tests using temp `DSH_HOME` and `ANIMA_CACHE_DIR`) and updated `dsh-plugin/README.md` and locales.

## v0.6.2 (2026-12-25)

### Added
- **Non-Blocking Update Check & One-Click Upgrade (`anima_core/updater.py`, `anima_core/config.py`, `anima_core/workbench.py`, `anima_core/ui/workbench.html`)**:
  - Added backend-only PyPI update check (`https://pypi.org/pypi/anima-core-engine/json`) with 24-hour user-level cache (stored in the OS user cache directory, outside `dataDir`, caching both successes and failures to avoid repeated retries) and non-blocking background refresh on Workbench load.
  - Added opt-out controls via Workbench toggle (`update_check_enabled` in `config.json`) or `ANIMA_UPDATE_CHECK=0`.
  - Added one-click **Upgrade Now** (`upgrade_engine`) directly in the Workbench with install-mode detection (`dsh_managed_venv`, `venv`, `pipx`, `pip`, `uvx`, `source`), post-upgrade import/version verification, automatic rollback to the previous version on partial-install breakage, and parent delegation (`anima-request-upgrade`) when embedded in DSH.
  - Added unit tests in `tests/test_updater.py` covering non-blocking cache hits, failure caching, opt-out, install-mode detection, rollback paths, `uvx` cache refresh, and dirty-worktree protection (total 83 Python unit tests).

## v0.6.1 (2026-12-25)

### Added & Changed
- **Allow `daily` Sessions to Read/Write `work` Worklogs (`anima_core/mcp_server.py`, `anima_core/engine.py`)**:
  - Updated `anima_write_diary` and `anima_read_diary` so `daily` sessions can explicitly pass `owner_key="work"` to read and write daily worklogs (`diaries/work/YYYY-MM-DD.md`), while keeping cross-persona diary access, `rp` → `work` access, and cross-owner `anima_forget` deletions strictly blocked.
  - `AnimaEngine.write_diary` now records `scenario="work"` whenever `owner_key == "work"`, so worklogs written during a `daily` chat remain visible to `work` mode session continuity.
  - Updated `anima_query` / `anima_save` `owner_key` schema descriptions and added regression tests (`test_daily_work_diary_access_and_isolation_boundaries`).
- **Workbench Command Reference Fold (`anima_core/ui/workbench.html`)**:
  - Added a collapsible **Command Reference** (`#ov-cmd-guide`) inside the Overview Scenario & Persona card with full bilingual ZH/EN copy and one-click copy buttons covering chat shortcut commands (`/animacore work`, `/animacore work none`, `/animacore daily`, `/animacore rp`, `/animacore <mode> <persona_id>`), natural-language Workbench triggers, and `anima-core` CLI subcommands.

## dsh-plugin v0.1.2 (2026-12-20)

### Fixed
- Default runtime now always uses the managed venv (never implicitly a source `.venv` or system Python), so the plugin bridge and the bundled `anima-core-mcp` row share the same interpreter. Explicit `pythonPath` remains an override (mirror it on the MCP row).
- The bridge now always passes an explicit data directory (`dataDir` → `ANIMA_DATA_DIR` → `~/.anima-core`), matching the MCP row's default. README documents overriding `anima-core-mcp` when `dataDir` or `pythonPath` are customised.

## dsh-plugin v0.1.1 (2026-12-20)

### Added
- **Self-bootstrapping DSH Plugin Runtime (`dsh-plugin/lib/runtime.js`, `dsh-plugin/lib/bridge-client.js`)**:
  - On first use the DSH plugin resolves the configured `pythonPath`, else the managed venv at `~/.dsh/anima-core/runtime/venv` (never implicitly a source `.venv` or system Python, so the bundled MCP row always sees the same interpreter) and bootstraps it with `uv` (or system Python 3.11+ / `pip`), installing `anima-core-engine>=0.4.1`. A lock file with stale-PID recovery avoids concurrent installers. The bridge always passes an explicit data directory (`dataDir`, else `ANIMA_DATA_DIR`, else `~/.anima-core`) so it matches the MCP row default.
- **Automatic MCP Server Registration (`dsh-plugin/cordis.patch.yml`)**:
  - The bundle now inserts the `anima-core-mcp` row (`@deepseek-ai/dsh-mcp-client`, stdio) alongside the `anima-core` plugin so `mcp__anima-core__*` tools appear without manual MCP configuration. Reconnect budget covers the first-run engine install window.
- Updated plugin README, locale descriptions and runtime tests (Antigravity, Claude Code and Codex adapters untouched).

## v0.6.0 (2026-12-20)

### Added
- **Anthropic Claude Code Adapter, Plugin Bundle & Marketplace (`anima_core/hooks/lifecycle.py`, `anima_core/claude_installer.py`, `anima_core/cli.py`, `claude-plugin/`, `.claude-plugin/marketplace.json`)**:
  - Added `ClaudeCodeAdapter` (`--host claude-code`) reusing the unified `LifecycleOrchestrator` with `claude:` session prefix isolation and automatic `latest_pending_hook_turn` correlation for hosts that omit `turn_id`.
  - Added full Claude Code plugin bundle (`claude-plugin/.claude-plugin/plugin.json`, `hooks/hooks.json`, `.mcp.json`, `skills/anima-core/SKILL.md`) and root marketplace manifest (`.claude-plugin/marketplace.json`), validated with `claude plugin validate`.
  - Added `anima-core install claude-code` (and `scripts/install_claude.py` / `scripts/claude_hook.py`) to idempotently configure `settings.json` hooks (normalizing POSIX `/` paths for Windows Git Bash compatibility), register the stdio MCP server via `claude mcp add-json` (default Workbench port `8768`), and maintain marked `CLAUDE.md` rules with clean `--uninstall`.
  - Extended `AnimaMcpServer` (`anima_open_workbench`) with Claude Code auto-detection and bilingual English/Chinese tool & rule descriptions so both domestic and overseas users can trigger `"Open the Anima Core Workbench"` / 「打开 Anima Core 工作台」 seamlessly.
  - Added unit and regression tests in `tests/test_claude_adapter.py` (total 75 Python unit tests).

## v0.5.1 (2026-12-20)

### Added & Improved
- **On-Demand Browser Workbench Launch for Codex & Non-Embedded MCP Hosts (`anima_core/mcp_server.py`, `anima_core/ui/workbench.html`, `anima_core/codex_installer.py`, `codex-plugin/`)**:
  - Updated `AnimaMcpServer` to detect host MCP App capability during `initialize`; on Codex or hosts with `ANIMA_WORKBENCH_BROWSER=1`, calling `anima_open_workbench(tab=...)` lazily starts a co-hosted local HTTP Workbench (default port `8767` with ephemeral fallback), opens `http://127.0.0.1:<port>/?tab=<tab>` in the default browser, and returns `workbench_url` while leaving Antigravity's native MCP App behavior untouched.
  - Added `?tab=` query-parameter tab activation to `workbench.html`.
  - Added official Codex `interface` presentation metadata (`displayName`, `logo`, `composerIcon`, `defaultPrompt`) to `codex-plugin/.codex-plugin/plugin.json`, tightened `AGENTS.md` / `SKILL.md` workbench trigger phrasing to "Open the Anima Core Workbench", and documented native `codex plugin marketplace add` installation in `README.md` / `README_zh.md`.

## v0.5.0 (2026-12-20)

### Added
- **Unified Host Lifecycle Architecture & OpenAI Codex Adapter (`anima_core/hooks/lifecycle.py`, `anima_core/hooks/session_end.py`, `anima_core/cli.py`, `anima_core/engine.py`)**:
  - Extracted a host-agnostic `LifecycleOrchestrator` paired with strictly typed event/result models (`SessionStart`, `TurnStart`, `TurnEnd`, `SessionEnd`) and separate wire-protocol adapters (`AntigravityAdapter` and `CodexAdapter`), keeping Antigravity's `injectSteps` output byte-compatible while cleanly implementing Codex's `hookSpecificOutput.additionalContext` (`SessionStart` / `UserPromptSubmit`) and side-effect-only `{}` (`Stop` / `SessionEnd`) protocols.
  - Added `source`-aware `SessionStart` handling (`startup`, `resume`, `clear`, `compact`) in `AnimaEngine.build_session_start_context`, ensuring `compact` injects only a lightweight recovery anchor + core memories without replaying cross-session handoffs or triggering Dreamer.
  - Extended `anima-core hook` CLI with `--host auto|antigravity|codex`, `user-prompt-submit`, and `session-end` stages, plus cwd-independent `scripts/codex_hook.py` wrapper for local source checkouts.
- **SQLite `hook_turns` & Persistent `distill_jobs` Queue (`anima_core/storage.py`, `anima_core/distiller.py`)**:
  - Added `hook_turns` keyed by `(session_id, turn_id)` to correlate `UserPromptSubmit` prompts with `Stop` `last_assistant_message` atomically and idempotently (falling back to `transcript_path` only when primary fields are absent), preserving captured records across `SessionEnd` with TTL-based pruning of expired entries.
  - Added `distill_jobs` to decouple turn capture from async memory distillation, supporting idempotent enqueueing, exponential-backoff retries (`failed` -> `dead_letter`), stale `running` lease recovery, and `anima_core.distiller --drain` worker consumption (retaining legacy `--payload-file` compatibility).
- **Codex Public Plugin Bundle & Idempotent Local Installer (`codex-plugin/`, `.agents/plugins/marketplace.json`, `anima_core/codex_installer.py`, `scripts/install_codex.py`)**:
  - Added portable public Codex plugin bundle (`codex-plugin/.codex-plugin/plugin.json`, `.mcp.json`, `skills/anima-core/SKILL.md`, `assets/logo.svg`) and local marketplace manifest (`.agents/plugins/marketplace.json`), omitting executable hooks from the public bundle for cross-surface portability.
  - Added `anima-core install codex` (and `scripts/install_codex.py`) to idempotently merge and cleanly uninstall `[mcp_servers.anima-core]` in `config.toml`, 4-stage `hooks.json`, and marked `AGENTS.md` blocks with isolated per-host `--data-dir` support.
  - Added unit and regression tests in `tests/test_codex_adapter.py` covering all Codex lifecycle stages, `compact` isolation, idempotency, `distill_jobs` recovery, Antigravity compatibility, installer round-trips, and public bundle structure.

## v0.4.1 (2026-12-19)

### Added
- **PyPI Packaging & Trusted Publishing (`pyproject.toml`, `.github/workflows/publish-pypi.yml`, `anima_core/__init__.py`, `plugin.json`)**:
  - Prepared PyPI distribution under the host-agnostic package name `anima-core-engine` (preserving the `anima-core` CLI entry point, PEP 639 MIT license metadata, and bundled `ui/workbench.html`).
  - Added GitHub Actions workflow (`publish-pypi.yml`) to validate tag/version parity, build `sdist` + `wheel`, smoke-test the installed wheel with the full unit test suite, and publish via PyPI OIDC Trusted Publishing on `v*` tags or manual dispatch.
- **Embedded Host Workbench & DSH Sidebar Panel (`anima_core/web_ui.py`, `anima_core/bridge.py`, `anima_core/cli.py`, `anima_core/ui/workbench.html`, `dsh-plugin/`)**:
  - Added `--web-port` to `anima-core bridge` to co-host the Workbench HTTP server inside the persistent bridge process (with automatic ephemeral-port fallback if the preferred port is busy) and return `web_url` via `ping` / `get_workbench_url` for future host adapters (DSH, Codex, Claude Code).
  - Added `allow_loopback_frame` flag to `create_http_server` (keeping `X-Frame-Options: SAMEORIGIN` by default for standalone `cli ui`, while allowing loopback `frame-ancestors` only when co-hosted for embedded panels) and added thread-safety `RLock` in `LocalOnnxEmbedder`.
  - Updated `workbench.html` to support generic `?embed=<host>` / `?transport=http` (bypassing MCP App handshake), initial `?theme=dark|light`, and live `anima-theme` `postMessage` synchronization.
  - Added `dsh-plugin/lib/client.js` (`main` + `sidebar.panellist` `Anima Core` entry) fetching the bridge's live `web_url` over `/anima-workbench` RPC (with `webServer.register` fallback for DSH Desktop 0.9.1 and default port `8766` to avoid colliding with Antigravity's `8765`) and syncing host theme changes via `MutationObserver`.
- **Experience Depth Presets & Memory Hygiene (`anima_core/config.py`, `anima_core/engine.py`, `anima_core/workbench.py`, `anima_core/ui/workbench.html`, `anima_core/distiller.py`, `anima_core/dreamer.py`)**:
  - Added one-click Context Depth & Experience Tier presets (`eco` / `balanced` / `immersive` / `custom`) and configurable `example_max_turns` in the Workbench Overview tab (`save_experience_config`) without disturbing saved distillation credentials, and moved the Overview stats into a symmetrical 4×2 dashboard grid directly beneath the Scenario & Persona card.
  - Polished Workbench UX across all 5 tabs (`workbench.html`, zh/en): upgraded the Experience Tier selector into 3 token/quota-annotated tier cards with a default-collapsed Advanced Parameters `<details>` drawer, translated raw Sleep Cycle readiness enum codes (`below_threshold`, `cooldown`, `locked`, `backlog`, `overnight`) into readable labels, softened primary labels while retaining technical identifiers in subtitles, and added conditional client-side pagination (`> 6` items) for `style_rules` and `corpus_pins`.
  - Hardened `distiller` prompt rules against promoting one-off turn commands into long-term requirements, tightened `dream_thought` TTL (default 2d, max 3d), and surfaced `dream_thought` memory IDs in session start prompts for easy `supersede_id` closure.
  - Added verbatim turn-quote guidance in `anima_save` `evidence` schema, host distillation cue, and `rules/AGENTS.md` to prevent fabricated quotes.
  - Added periodic `core` memory refresh (every 12 turns) and mid-conversation `style_rules` cap decay (`4 -> 2` on routine turns, restoring `4` on refresh turns) in `build_turn_context` so hook-based hosts (e.g. Antigravity) avoid losing core memories after long-chat compression while reducing per-turn token accumulation.

## v0.4.0 (2026-12-18)

### Added
- **DeepSeek Harness (`dsh`) Cordis Adapter & Persistent Stdio Bridge (`anima_core/bridge.py`, `anima_core/engine.py`, `dsh-plugin/`)**:
  - Added `build_dsh_contract_section()` (byte-identical session contract, visual reference index, and static-dated `core` memories) and `build_dsh_runtime_section()` (first-turn-only continuity/diary/thoughts, 24h-cooled dream readiness cue, stable-first ordering, and reduced example turns) in `engine.py` to preserve prompt prefix caching and reduce per-turn token footprint.
  - Added persistent NDJSON stdio bridge (`anima-core bridge`) supporting `ping` (with `default_contract` warm-up), `get_contract`, `prefetch_turn`, `turn_end` (async distiller/dreamer dispatch), `dispose_session`, and `--readonly-lume-sync`.
  - Added `dsh-plugin` (`anima-dsh-plugin`) Cordis bundle registering `anima:persona` (`section`, `interpolate: false`) and `anima:runtime` (`context`, `interpolate: false`), non-blocking memory-only `text()` reads with last-runtime fallback, `session/disposed` cleanup, and per-session conflict detection.
- **Affect Silence, Concrete Event Reasons, Deduplication & Timestamp Preservation (`anima_core/affect.py`, `anima_core/retrieval.py`, `anima_core/importer.py`, `anima_core/tokenizer.py`, `anima_core/engine.py`)**:
  - Suppressed `【此刻心境】` prompt injection when affect stays near baseline without an active event, and enriched `quick_sense_turn` `last_reason` with concrete conversation context excerpts.
  - Added optional `mood_note` to `anima_save(kind="diary")` / `write_diary` so diaries render authentic persona mood notes (suppressing boilerplate calm snapshots in Markdown while retaining structured metrics).
  - Added near-duplicate folding in `hybrid_recall` (protecting polarity conflicts and distinct numeric identifiers) and cross-scope fuzzy deduplication in `import_dsh_readonly`.
  - Preserved original `lume` / `fish` timestamps (`created_at` / `updated_at`) during read-only import, assigned accurate default `epistemic_type` for dated imports, and formatted injected memory/diary/handoff dates as `YYYY-MM-DD（N天前）`.
- **Multi-Agent Data Directory Isolation (`anima_core/cli.py`, `anima_core/bridge.py`, `dsh-plugin/lib/bridge-client.js`)**:
  - Added unified `--data-dir` support across `mcp`, `hook`, `ui`, and `bridge` CLI subcommands, propagating `ANIMA_DATA_DIR` to spawned background `distiller` / `dreamer` subprocesses and loading each directory's own `config.json`.

## v0.3.3 (2026-12-15)

### Added
- **Persona Visual Assets: Avatar Cropper & Multi-Image Reference Gallery (`storage.py`, `engine.py`, `workbench.py`, `web_ui.py`, `ui/workbench.html`)**:
  - Upgraded SQLite schema (`v7 -> v8 -> v9` with pre-migration native hot backup) adding `avatar_path`, `reference_image_path`, and `reference_images_json` to `personas` (included in `persona_revisions` snapshots and rollbacks, automatically migrating legacy single-reference paths into the gallery).
  - Stored visual assets locally under `<data_dir>/assets/personas/<persona_id>/` (avatar + `refs/<image_id>.<ext>`) up to `20 MiB` per file, enforcing magic-byte format validation (`PNG`, `JPEG`, `WebP`, `GIF` only, blocking `SVG`) and strict path-traversal containment.
  - Added `upload_persona_image`, `update_persona_image_label`, `clear_persona_image`, and `get_persona_image` workbench actions, plus HTTP Web UI endpoints `GET /api/persona-image` and raw binary `POST /api/upload-persona-image` (guarded by `Host`/`Origin`/`X-Anima-Token`).
  - Added a built-in zero-dependency `<canvas>` 1:1 avatar cropper modal (pan/zoom/circular guide exporting `512×512`), a multi-image reference gallery with editable labels and lightbox preview, and an opt-out high-quality image optimizer (`<= 2048px` WebP) in the Workbench Personas tab.
  - Appended a compact one-line `〔视觉参考（按需读取，勿每轮重复加载）〕` path index to `build_session_start_context` when a persona has visual assets, keeping routine turn context free of image tokens while letting the model read reference images on demand.

### Fixed & Improved
- **Workbench Safety Guards, Revision Pagination & Affect Panel Lock (`storage.py`, `engine.py`, `ui/workbench.html`)**:
  - Skipped generating redundant `persona_revisions` snapshots on persona image upload/rename/clear (`upsert_persona(..., record_revision=False)`), and added client-side pagination (`5` per page by default) to the Version Snapshots & Rollback list.
  - Replaced all native `window.confirm` / `window.prompt` calls with an in-app modal (`#action-confirm-mask`) compatible with both HTTP Web UI and sandboxed MCP App iframes, covering permanent memory deletion, all diary deletions, persona image deletion, style rule / pinned example deletion, persona archiving, snapshot rollback, and affect reset.
  - Added a default read-only lock (`#btn-toggle-affect-lock`, auto-relocking on persona switch or save/reset) to the 10-Dim Live Affect sliders and action buttons to prevent accidental drag edits.

## v0.3.2 (2026-12-15)

### Added
- **Workbench Pagination & Date-Range Filtering (`workbench.py`, `storage.py`, `ui/workbench.html`)**:
  - Added backend pagination (`mem_page`/`mem_page_size`, `diary_page`/`diary_page_size`, returning `memory_pagination` and `diary_pagination`) removing the previous `2000` memory / `200` diary display caps, and skipped BLOB embedding deserialization in workbench list queries (`include_embedding=False`).
  - Added date-range filtering (`mem_date_from`/`mem_date_to` following `created_at` or `updated_at` by sort mode, and `diary_date_from`/`diary_date_to` by `entry_date`), quick presets (`Last 7d`, `This Month`, `All Time`), page-size selectors, page jumper, and automatic page reset/clamping.
- **Cross-Session Continuity & `PreInvocation` Turn-0 Fallback (`engine.py`, `storage.py`, `mcp_server.py`, `hooks/pre_invocation.py`, `hooks/stop.py`)**:
  - Added A+B cross-session continuity: explicit `anima_save(kind="handoff")` (`session_handoff` slots with 48h TTL and per-slot supersede) plus automatic last-turn tail recording (`session_states` / `last_turn_tail`) and recent diary snippet injection across new windows within strict scenario/persona isolation.
  - Added `PreInvocation` turn-0 cold-start fallback so hosts that do not run `SessionStart` still receive the persona contract, `core` memories, and cross-session continuity on the first turn without duplicating them on subsequent turns.

### Fixed & Improved
- **Distiller Update & Core-Dedup Safety (`distiller.py`, `engine.py`, `rules/AGENTS.md`)**:
  - Hardened `UPDATE` and `core` deduplication guards against overwriting or duplicating core memories, and softened diary/initiative wording in `rules/AGENTS.md`.
- **Version Metadata Alignment (`__init__.py`, `ui/workbench.html`)**:
  - Synced `anima_core.__version__` (used by MCP `serverInfo.version`) and Workbench `appInfo.version` with `0.3.2`.

## v0.3.1 (2026-12-13)

### Added & Changed
- **Antigravity Plugin Marketplace Packaging & Unified CLI (`anima_core/cli.py`, `anima_core/hooks/`, `pyproject.toml`)**:
  - Packaged lifecycle hooks into `anima_core.hooks` and added unified `anima-core` CLI entry points (`mcp`, `hook session-start|pre-invocation|stop`, `ui`), keeping `hooks/*.py` as compatibility wrappers.
  - Added root `plugin.json`, portable `uvx`-based `mcp_config.json` & `hooks.json` (`SessionStart` timeout `60s`), `rules/AGENTS.md`, and `assets/logo.svg`, passing `agy plugin validate --strict .`.
  - Updated `DEFAULT_DATA_DIR` (`config.py`) to default to `~/.anima-core` for packaged installs while preserving local workspace `.anima-core` fallback when running from source.
  - Updated `README.md` and `README_zh.md` with `agy plugin install` and `uvx` pre-warm instructions.

## v0.3.0 (2026-12-13)

### Added
- **Sleep Cycle Consolidation & Pending Proposals (`dreamer.py`, `engine.py`, `mcp_server.py`, `hooks/session_start.py`, `hooks/stop.py`, `workbench.py`, `ui/workbench.html`)**:
  - Added conditional low-frequency Sleep Cycle orchestration (`evaluate_dream_readiness`) gated by a `12h` global cooldown and `600s` lock-owner concurrency guard, triggering either on backlog (`>= 18h` and `>= 6` unprocessed `episodic` memories) or overnight cold start (`>= 8h` idle and `>= 2` `episodic` memories).
  - Restricts background execution (`resolve_dream_endpoint`) to explicitly configured cloud APIs (never falling back to local 4B models) or delegates to the host chat model (`anima_query(mode="dream_context")` + `anima_save(kind="dream")`).
  - Synthesizes `belief` records (`derived_from` provenance + non-core `supersede_ids` cleanup), short-lived `dream_thought` cues (`tier="temporary"`, injected on `SessionStart` within scenario/persona isolation), and `dream_reflection` diary entries; routes any high-sensitivity `core`/persona/protocol/style changes into `dream_proposals` for explicit approval via chat (`anima_save(kind="dream_decision")`) or Workbench Overview (`run_dream_cycle`, `resolve_dream_proposal`).
- **5-Mode Memory Distillation Engine, Quality Guards & Workbench UI (`distiller.py`, `engine.py`, `config.py`, `hooks/stop.py`, `workbench.py`, `ui/workbench.html`)**:
  - Added zero-dependency OpenAI-compatible background distiller supporting 5 configurable modes (`distill_mode`: `auto` | `host` | `local` | `api` | `off`): `auto` uses configured API or probes local Ollama (`11434`) / LM Studio (`1234`), falling back cleanly to Tier 0 L0 rules; `host` skips external LLM calls and injects a gated `[记忆蒸馏模式=host]` cue so the main chat model distills directly via `anima_save`.
  - Added free L0 pre-filter gate (`should_distill_turn`), `Stop` hook detached subprocess dispatch with tail transcript reading (`extract_latest_assistant_from_transcript`), and `ADD`/`UPDATE`/`NOOP` deduplication with read-only `core` visibility and overwrite protection.
  - Enforced 5-dimension memory quality guards: self-contained phrasing rules, `attribution` filtering (drops unconfirmed `assistant_only`, binds `agreement`), optional `ttl_days` routing to `temporary`, and `verify_quote_in_source` verbatim checking (clearing fabricated quotes and downgrading to `inference`, while attaching `conversation_id` provenance).
  - Added `save_config_fields`, key-redacted `status_summary.distill` metadata (`has_api_key`), and a bilingual Workbench Overview card (`save_distill_config`).
- **Progressive Disclosure in `anima_query` (`mcp_server.py`, `engine.py`)**:
  - Added `detail="index"|"full"` to `recall` mode (returning compact 60-char summaries without full `evidence`/`text`) and `mode="detail"` (`memory_ids` -> `get_memory_details`) with full scenario/channel isolation enforcement.
- **Configurable Read-Only Core Invariants & 4-Layer Kernel Stability (Schema v6)**:
  - Upgraded SQLite schema (`v5 -> v6` with pre-migration native hot backup) to store optional per-persona `core_invariants`, `rp_keep_core`, `recency_anchor_enabled`, and `write_guard_enabled`, with full `persona_revisions` snapshot and `rollback_persona` support.
  - **Top-Pinned Contract + `rp` Meta-Framing (`persona.py`)**: Pins non-empty `core_invariants` at the top of `build_contract_prompt` in `work`/`daily` and in `rp` when `rp_keep_core=true` using `〔戏中戏契约〕` meta-framing; pure-immersion characters can disable it via `rp_keep_core=false` or `core_invariants=[]`.
  - **Turn-End Recency Anchor (`engine.py`)**: Appends a compact one-line `[内核锚点: ...]` (up to 4 invariants, truncated at 16 chars each) at the end of `build_turn_context` to counter long-context drift.
  - **Symmetric Invariant Write Guard (`persona.py` / `engine.py`)**: Adds mechanism-neutral `detect_invariant_conflict` checks to `add_style_rule` and `remember(scope="persona")` (including `Stop` hook auto-captures), blocking rules or memories that directly negate configured invariants while remaining transparent when no invariants are set.
  - **MCP, Presets & Workbench**: Added the 4 optional parameters to `anima_upsert_persona`; added starter examples (`aria-mentor` and `momo-daily` with invariants + `rp_keep_core=true`; `nox-chronicle` with `core_invariants=[]` and `rp_keep_core=false`); added bilingual Workbench Persona editor fields and live assertions.
- **Time & Per-Persona Interaction Gap Awareness in Turn Headers (`engine.py`, `storage.py`, `config.py`)**:
  - Appends `[时间=YYYY-MM-DD HH:MM]` to `build_turn_context` headers and conditionally surfaces `| 距上次=...` once when the gap since that persona's previous real turn meets `gap_hint_hours` (default `2.0`, configurable in `config.json`, `0` disables).
  - Tracks per-persona `last_turn_at:<persona_id>` in `runtime_state` (with legacy fallback to `session_states.last_seen_at` via `get_last_persona_seen_at`) so `SessionStart`, `/animacore` mode switches, and concurrent windows in other scenarios/personas do not mask or inflate interaction gaps.

### Fixed & Improved
- **Distiller P0 Attribution & Confirmation Gate Hardening (`distiller.py`, `engine.py`, `hooks/stop.py`)**:
  - `parse_distill_actions` now strictly drops unknown `attribution` values instead of defaulting to `user`; `distill_turn_memories` downgrades assistant-quoted `agreement` claims to `inference` unless the user turn is an explicit short confirmation (`is_short_confirmation`).
  - `hooks/stop.py` selectively loads the latest assistant reply to let valid short confirmations (`同意`, `按这个来`, `ok`, etc.) enter distillation when backed by a substantive assistant proposal, while prompts explicitly forbid upgrading tentative ideas (`考虑`/`打算`/`试试`) into long-term preferences.
- **Workbench Presets & Full Dream Reflection Rendering (`ui/workbench.html`, `engine.py`)**:
  - Expanded quick presets with `Gemini API` (`gemini-3.5-flash-lite`), `OpenAI`, `Qwen (DashScope)`, `Kimi (Moonshot)`, `SiliconFlow`, and `OpenRouter` alongside `DeepSeek`, `Ollama`, and `LM Studio`.
  - Removed the 120-character truncation on `dream_last_report.summary`, added full-diary backfill when loading older truncated reports (with isolation checks), and clarified `host` vs cloud API triggers on the Sleep Cycle card.
- **Workbench Distillation UI Layout & Validation Guards (`ui/workbench.html`, `workbench.py`)**:
  - Replaced cramped single-row endpoint inputs with a responsive CSS grid with explicit field labels to prevent placeholder/text clipping on narrow side panes.
  - Added quick-fill preset buttons (`DeepSeek`, `Ollama`, `LM Studio`), a `Clear Saved Key` action (`clear_api_key`), and bidirectional validation blocking incomplete `api` or `auto`+key configurations (missing `Base URL` or `Model`).
- **Retrieval Unigram Noise, Thresholds & `daily` Scope Weighting (`tokenizer.py`, `retrieval.py`, `engine.py`)**:
  - Updated `bm25_rank` to reject documents that match zero strong tokens (bigrams, alphanumerics, or standalone 1-char CJK words) and only collide on isolated `_ch` unigrams below `max(2, ceil(0.5 * unigrams))`, preventing stray character collisions across unrelated memories.
  - Raised solo-vector recall threshold (`vector_solo_threshold=0.42` vs `vector_threshold=0.36` with BM25 agreement), added relative top-score tail pruning (`min_score_ratio=0.50`), and strengthened `episodic` time decay (30-day half-life, freshness `0.78 + 0.22 * importance + 0.28 * decay`).
  - Added `daily` scope weighting in `AnimaEngine.recall` (`persona=1.15`, `shared_user=0.90`) so active-persona memories outrank generic user background at comparable relevance.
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
