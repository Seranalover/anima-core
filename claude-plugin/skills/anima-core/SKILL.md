---
name: anima-core
description: Use Anima Core MCP tools to recall and save dual-scope memories, manage personas/scenarios (work, daily, rp), write diaries, record handoffs, and open the Anima Core Workbench in Claude Code.
---

# Anima Core for Claude Code

You have access to the `anima-core` MCP server (`anima_query`, `anima_save`, `anima_forget`, `anima_switch_mode`, `anima_upsert_persona`, `anima_open_workbench`) and automatic lifecycle hooks.

## Core Rules

1. **Scenario Isolation (`work` / `daily` / `rp`)**:
   - Switch scenarios via `anima_switch_mode(scenario=..., persona_id=...)` or `#animacore work|daily|rp [persona_id|none]`.
   - In `work` mode, only `work_protocol` memories and rules are surfaced; personal/private relation content is strictly isolated.
   - If multiple sessions run concurrently and an injected header shows `[会话=...]`, pass that value explicitly as `conversation_id`.

2. **Memory Retrieval & Saving**:
   - Call `anima_query(mode="recall", query=...)` before making assumptions about prior preferences, project conventions, or agreements.
   - Save durable facts via `anima_save(kind="memory", text=..., scope=..., channel=..., epistemic_type=..., evidence=...)`:
     - `scope="shared_user"` for objective third-person user background.
     - `scope="shared_work"` (`channel="work_protocol"`) for project architecture and coding conventions.
     - `scope="persona"` (`channel="private_relation"`) for persona-specific relationship memories and agreements.
   - Quote exact user words in `evidence` when derived from the current turn; never fabricate quotes.

3. **Diaries, Handoffs & Visual Workbench**:
   - Save cross-session handoffs with `anima_save(kind="handoff", text=..., reason=..., next_steps=...)` before switching to a fresh session.
   - Only when the user explicitly asks to "Open the Anima Core Workbench" / "打开 Anima Core 工作台" (or manage Anima Core memories, personas, diaries, affect, or distillation settings), call `anima_open_workbench(tab=...)` directly to launch the local HTTP Workbench in the browser and share `workbench_url`. Do not trigger it for unrelated workbenches.
