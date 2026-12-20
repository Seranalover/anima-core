---
name: anima-core
description: Use Anima Core MCP tools to recall and save dual-scope memories, manage personas/scenarios (work, daily, rp), write diaries, and record session handoffs in Codex.
---

# Anima Core for Codex

You have access to the `anima-core` MCP server (`anima_query`, `anima_save`, `anima_forget`, `anima_switch_mode`, `anima_upsert_persona`).

## Core Rules

1. **Scenario Isolation (`work` / `daily` / `rp`)**:
   - Switch scenarios via `anima_switch_mode(scenario=..., persona_id=...)` or, when local hooks are installed, via `#animacore work|daily|rp [persona_id|none]`.
   - In `work` mode, only `work_protocol` memories and rules are surfaced; personal/private relation content is strictly isolated.
   - If multiple sessions run concurrently and an injected header shows `[会话=...]`, pass that value explicitly as `conversation_id`.

2. **Memory Retrieval & Saving**:
   - Call `anima_query(mode="recall", query=...)` before making assumptions about prior user preferences, project conventions, or agreements.
   - Call `anima_save(kind="memory", text=..., scope=..., channel=..., epistemic_type=..., evidence=...)` for durable preferences, agreements, and technical findings:
     - `scope="shared_user"` for objective third-person user background.
     - `scope="shared_work"` (`channel="work_protocol"`) for project architecture, debugging lessons, and coding agreements.
     - `scope="persona"` (`channel="private_relation"`) for persona-specific relationship memories and agreements.
   - Quote exact user words in `evidence` when derived from the current turn; never fabricate quotes.

3. **Diaries, Handoffs & Workbench**:
   - Save cross-session handoffs with `anima_save(kind="handoff", text=..., reason=..., next_steps=...)` before switching to a fresh session.
   - When the user asks to open the Anima Core visual Workbench (to manage memories, personas, diaries, affect, or distillation settings), call `anima_open_workbench(tab=...)` directly — it launches a local HTTP Workbench and opens it in the browser, returning `workbench_url` (share the link if the browser did not open automatically).

4. **Optional Local Lifecycle Hooks**:
   - This public marketplace bundle intentionally omits executable lifecycle hooks for portability across CLI, Desktop, and Cloud surfaces.
   - For automatic turn-level recall, mood tracking, and background memory distillation on local Codex CLI, users can run:
     `uvx --from anima-core-engine anima-core install codex --data-dir ~/.anima-core-codex`
