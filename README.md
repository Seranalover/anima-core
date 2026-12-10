# Anima Core

English | [简体中文](README_zh.md)

**A dual-scope memory, hybrid local retrieval, narrative affect, and dual-mode persona engine for AI agents.**

Anima Core bridges the gap between **engineering assistants** (who need strict technical memory, low token overhead, and zero roleplay noise) and **companion/roleplay personas** (who need per-character memory isolation, organic mood continuity, and narrative diaries) — in one lightweight, local-first core.

> **Current Host Support**:
> - **Antigravity**: Production-ready native plugin (MCP Server + Lifecycle Hooks + Native MCP App Workbench + Local HTTP Web UI).
> - **DeepSeek Harness (`dsh`)**: In Roadmap (thin Cordis adapter reusing the same `anima_core` engine and SQLite database).

---

## Key Features

- **3-Mode Scenario Isolation (`work` / `daily` / `rp`)**
  - **`work` (Dual-Mode)**: Run either as a pure engineering assistant (`persona=none`), or keep your active persona **on-duty** — dropping brackets, cuteness, and idle chatter while keeping her/his judgment baseline and shared work/communication agreements.
  - **`daily`**: Active `persona` memories + strictly objective `shared_user` background.
  - **`rp`**: Strict character sandbox — reads **only** the active character's `persona` memories; brand-new characters start completely clean.
  - **Anti-Pollution Guard**: Prevents saving first-person relational statements into shared user/work pools.
- **Zero-API Local Hybrid Retrieval**: Improved Chinese/English BM25 + quantized local ONNX embeddings (`Xenova/bge-small-zh-v1.5`, 512-dim) + Reciprocal Rank Fusion (RRF). Automatically falls back to pure BM25 in milliseconds if no model is cached.
- **Number-Free Narrative Affect**: Tracks 8 Plutchik emotions + `affection` & `guard` in SQLite for visualization and background time digestion, while injecting **pure natural-language inner mood notes** (`【此刻心境】`, zero decimals or stat names) so the LLM never acts mechanically off numbers.
- **SQLite + Markdown Dual-Write Diaries**: Isolated per character (or `work` devlogs), capturing mood snapshots at write time and syncing clean daily `.md` files automatically.
- **Dual-Transport Visual Workbench**: Zero-build single-file HTML UI running both inside **Antigravity's native side pane / sidebar (MCP App)** and as a **standalone local HTTP Web UI**, featuring memory sorting, tag clouds, grouped collapsible views, recall score debugging, persona editing, and affect sliders.
- **3 Starter Persona Presets**: Fresh installs include `aria-mentor`, `momo-daily`, and `nox-chronicle` so new users can test `work` / `daily` / `rp` transitions immediately.

---

## Quick Start (Python 3.11+)

```bash
git clone https://github.com/Seranalover/anima-core.git
cd anima-core
python scripts/setup.py
```

`setup.py` automatically:
1. Creates an isolated `.venv` (pinning `onnxruntime==1.20.1` on Windows to avoid global DLL conflicts);
2. Downloads and verifies the quantized local ONNX model (pass `--skip-model` for BM25-only zero-download mode);
3. Seeds the 3 starter personas if your database is empty (pass `--no-presets` to skip);
4. Installs the Antigravity plugin to `~/.gemini/config/plugins/anima-core` and runs the unit test suite.

Open a new Antigravity conversation (or restart the MCP server) and open **Anima Core** from the side pane `+` menu or left sidebar — or launch the standalone browser console:

```bash
.venv/Scripts/python scripts/serve_ui.py --open   # Linux/macOS: .venv/bin/python
```

---

## 30-Second Low-Interruption Setup

Anima Core minimizes confirmation popups out of the box:
1. **6 Cohesive Tools**: All everyday reads and non-destructive writes are consolidated into **`anima_query`** and **`anima_save`**. Click **Always Allow** once on each (or add them under *Settings → Permission Grants*), while keeping **`anima_forget`** and **`anima_upsert_persona`** protected.
2. **Zero-Cost `Stop` Hook Capture**: Automatically senses mood shifts and captures clear declarative preferences silently after each turn.
3. **Hook Mode Shortcuts**: Type `/animacore work`, `/animacore work none`, `/animacore daily <persona_id>`, or `/animacore rp <persona_id>` to switch modes with zero permission prompts.

---

## Known Limitations & Roadmap

- **Global active persona state**: Because Antigravity's stdio MCP server does not receive `conversationId`, `active_scenario` and `active_persona` are global across concurrent chat tabs (use `/animacore` to switch when jumping between concurrent persona tabs).
- **Heuristic `Stop` capture**: Built-in silent capture uses lightweight zero-LLM rules; complex nuanced facts still rely on `anima_save`.
- **Roadmap**:
  - [ ] DeepSeek Harness (`dsh`) Cordis plugin adapter
  - [ ] Optional background small-LLM consolidation & causal memory links
  - [ ] Scheduled/proactive diary reflection & check-ins

---

## Documentation

- Full Architecture, Schema & Formulas: [docs/SYSTEM.md](docs/SYSTEM.md)
- Optional read-only migration from DSH (`lume` / `dsh-fish-memory` / `dsh-feiyu-mood`):
  ```bash
  .venv/Scripts/python scripts/import_dsh_readonly.py
  ```

## License

[MIT](LICENSE)
