"""Anthropic Claude Code 幂等安装/卸载器：合并 settings.json (Hooks)、MCP 配置与 CLAUDE.md。"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

CLAUDE_BLOCK_START = "<!-- anima-core:start -->"
CLAUDE_BLOCK_END = "<!-- anima-core:end -->"
ANIMA_CLAUDE_MARKERS = (
    "anima-core hook",
    "anima_core.cli hook",
    "claude_hook.py",
)

DEFAULT_CLAUDE_DATA_DIR = Path.home() / ".anima-core-claude"

CLAUDE_MD_RULES = """# Anima Core Guidelines (Claude Code)

You are connected to the `anima-core` dual-scope memory, affect, and scenario-isolated persona engine.

1. **Scenario Isolation & Session IDs**:
   - Three scenarios are supported: `work` (engineering/study), `daily` (everyday chat), and `rp` (roleplay), isolated per session.
   - To switch scenarios quickly without MCP prompts, users can prefix messages with `#animacore work|daily|rp [persona_id|none]`, or you can call `anima_switch_mode`.
   - Standard MCP stdio `tools/call` does not carry the host `session_id`; when multiple sessions are active concurrently (or if a tool warns `CONCURRENT_SESSIONS_AMBIGUOUS`), read `[会话=...]` from the injected header and pass it explicitly as `conversation_id`.
2. **Memory Retrieval & Saving**:
   - Call `anima_query(mode="recall", query=...)` to inspect relevant past memories, diaries, or status.
   - Save durable facts, agreements, and preferences via `anima_save(kind="memory", ...)`:
     - `shared_user` for objective third-person user background.
     - `shared_work` (`channel="work_protocol"`) for project conventions and engineering notes.
     - `persona` (`channel="private_relation"`) for persona-specific relationship memories and agreements.
   - Quote exact user words in `evidence: [{"type": "turn", "quote": "..."}]` when derived from the current turn; never fabricate quotes.
3. **Diaries, Handoffs & Visual Workbench**:
   - Before switching to a fresh session on a long task, save a concise handoff with `anima_save(kind="handoff", ...)`.
   - Only when the user explicitly asks to "Open the Anima Core Workbench" / "打开 Anima Core 工作台" (or manage Anima Core memories, personas, diaries, affect, or distillation settings), call `anima_open_workbench(tab=...)` directly — it launches the local HTTP Workbench in the browser and returns `workbench_url` (or tell the user they can run `anima-core ui --data-dir ~/.anima-core-claude`). Do not trigger it for unrelated workbenches.
"""


def resolve_claude_paths(scope: str = "user", project_dir: Path | None = None) -> dict[str, Path]:
    """返回 Claude Code 配置文件路径集合。"""
    if scope == "project":
        root = Path(project_dir or Path.cwd()).expanduser().resolve()
        claude_dir = root / ".claude"
        return {
            "claude_dir": claude_dir,
            "settings_json": claude_dir / "settings.json",
            "mcp_json": root / ".mcp.json",
            "claude_md": root / "CLAUDE.md",
        }
    env_dir = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    claude_dir = Path(env_dir).expanduser().resolve() if env_dir else (Path.home() / ".claude")
    return {
        "claude_dir": claude_dir,
        "settings_json": claude_dir / "settings.json",
        "mcp_json": Path.home() / ".claude.json",
        "claude_md": claude_dir / "CLAUDE.md",
    }


def _remove_marked_block(text: str, start_marker: str, end_marker: str) -> str:
    pattern = re.compile(
        rf"\n?{re.escape(start_marker)}[\s\S]*?{re.escape(end_marker)}\n?",
        re.MULTILINE,
    )
    cleaned = pattern.sub("\n", text)
    return cleaned.strip() + "\n" if cleaned.strip() else ""


def _upsert_marked_block(existing: str, block: str, start_marker: str, end_marker: str) -> str:
    base = _remove_marked_block(existing, start_marker, end_marker).rstrip()
    if not base:
        return block.rstrip() + "\n"
    return base + "\n\n" + block.rstrip() + "\n"


def _posix_cmd_path(path_str: str) -> str:
    """Claude Code 在 Windows 下通过 Git Bash (/usr/bin/bash) 执行 hook，必须用正斜杠避免反斜杠被吃掉。"""
    normalized = str(path_str).replace("\\", "/")
    return f'"{normalized}"' if " " in normalized else normalized


def _build_hook_command(
    stage: str,
    *,
    mode: str,
    python_exe: str,
    data_dir: Path,
    project_root: Path | None = None,
) -> str:
    dd_arg = _posix_cmd_path(str(data_dir))
    if mode == "python":
        py_arg = _posix_cmd_path(python_exe)
        if project_root is not None:
            wr_arg = _posix_cmd_path(str((project_root / "scripts" / "claude_hook.py").resolve()))
            return f"{py_arg} {wr_arg} {stage} --data-dir {dd_arg}"
        return f"{py_arg} -m anima_core.cli hook --host claude-code {stage} --data-dir {dd_arg}"
    return f"uvx --from anima-core-engine anima-core hook --host claude-code {stage} --data-dir {dd_arg}"


def build_claude_hooks_entries(
    *,
    mode: str = "uvx",
    python_exe: str | None = None,
    data_dir: Path | None = None,
    project_root: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """构建符合 Claude Code hooks 规范的 4 阶段钩子条目。"""
    py = python_exe or sys.executable
    dd = (data_dir or DEFAULT_CLAUDE_DATA_DIR).expanduser().resolve()
    return {
        "SessionStart": [
            {
                "matcher": "",
                "hooks": [
                    {
                        "type": "command",
                        "command": _build_hook_command(
                            "session-start", mode=mode, python_exe=py, data_dir=dd, project_root=project_root
                        ),
                        "timeout": 20,
                    }
                ],
            }
        ],
        "UserPromptSubmit": [
            {
                "matcher": "",
                "hooks": [
                    {
                        "type": "command",
                        "command": _build_hook_command(
                            "user-prompt-submit", mode=mode, python_exe=py, data_dir=dd, project_root=project_root
                        ),
                        "timeout": 15,
                    }
                ],
            }
        ],
        "Stop": [
            {
                "matcher": "",
                "hooks": [
                    {
                        "type": "command",
                        "command": _build_hook_command(
                            "stop", mode=mode, python_exe=py, data_dir=dd, project_root=project_root
                        ),
                        "timeout": 15,
                    }
                ],
            }
        ],
        "SessionEnd": [
            {
                "matcher": "",
                "hooks": [
                    {
                        "type": "command",
                        "command": _build_hook_command(
                            "session-end", mode=mode, python_exe=py, data_dir=dd, project_root=project_root
                        ),
                        "timeout": 8,
                    }
                ],
            }
        ],
    }


def _is_anima_hook_group(group: Any) -> bool:
    if not isinstance(group, dict):
        return False
    hooks = group.get("hooks")
    if not isinstance(hooks, list):
        return False
    for item in hooks:
        if isinstance(item, dict):
            cmd = str(item.get("command") or "")
            if any(m in cmd for m in ANIMA_CLAUDE_MARKERS):
                return True
    return False


def _merge_settings_hooks(
    existing_raw: str | None,
    anima_entries: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    data: dict[str, Any] = {}
    if existing_raw and existing_raw.strip():
        parsed = json.loads(existing_raw)
        if isinstance(parsed, dict):
            data = parsed
    hooks_obj = data.get("hooks")
    if not isinstance(hooks_obj, dict):
        hooks_obj = {}
        data["hooks"] = hooks_obj

    for event_name, new_groups in anima_entries.items():
        cur_list = hooks_obj.get(event_name)
        kept = [g for g in cur_list if not _is_anima_hook_group(g)] if isinstance(cur_list, list) else []
        hooks_obj[event_name] = kept + new_groups
    return data


def _strip_anima_from_settings_hooks(existing_raw: str) -> dict[str, Any]:
    parsed = json.loads(existing_raw) if existing_raw.strip() else {}
    if not isinstance(parsed, dict):
        return {}
    hooks_obj = parsed.get("hooks")
    if not isinstance(hooks_obj, dict):
        return parsed
    for event_name in list(hooks_obj.keys()):
        cur_list = hooks_obj.get(event_name)
        if isinstance(cur_list, list):
            kept = [g for g in cur_list if not _is_anima_hook_group(g)]
            if kept:
                hooks_obj[event_name] = kept
            else:
                del hooks_obj[event_name]
    if not hooks_obj:
        parsed.pop("hooks", None)
    return parsed


def _build_mcp_server_spec(
    *,
    mode: str,
    python_exe: str,
    data_dir: Path,
    project_root: Path | None = None,
) -> dict[str, Any]:
    env_map: dict[str, str] = {
        "ANIMA_DATA_DIR": str(data_dir),
        "ANIMA_WORKBENCH_BROWSER": "1",
        "ANIMA_WORKBENCH_PORT": "8768",
        "PYTHONUTF8": "1",
    }
    if mode == "python":
        if project_root is not None:
            env_map["PYTHONPATH"] = str(project_root.resolve())
        return {
            "type": "stdio",
            "command": python_exe,
            "args": ["-m", "anima_core.mcp_server"],
            "env": env_map,
        }
    return {
        "type": "stdio",
        "command": "uvx",
        "args": ["--from", "anima-core-engine", "anima-core", "mcp"],
        "env": env_map,
    }


def _upsert_mcp_json(mcp_path: Path, spec: dict[str, Any]) -> None:
    data: dict[str, Any] = {}
    if mcp_path.exists():
        raw = mcp_path.read_text(encoding="utf-8").strip()
        if raw:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                data = parsed
    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
        data["mcpServers"] = servers
    servers["anima-core"] = spec
    mcp_path.parent.mkdir(parents=True, exist_ok=True)
    mcp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _remove_mcp_json(mcp_path: Path) -> bool:
    if not mcp_path.exists():
        return False
    raw = mcp_path.read_text(encoding="utf-8").strip()
    if not raw:
        return False
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        return False
    servers = parsed.get("mcpServers")
    if not isinstance(servers, dict) or "anima-core" not in servers:
        return False
    del servers["anima-core"]
    mcp_path.write_text(json.dumps(parsed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return True


def _try_claude_cli_mcp_add(spec: dict[str, Any], scope: str) -> bool:
    exe = shutil.which("claude")
    if not exe:
        return False
    try:
        # 先清理旧同名条目，保证幂等更新
        subprocess.run(
            [exe, "mcp", "remove", "--scope", scope, "anima-core"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        res = subprocess.run(
            [exe, "mcp", "add-json", "--scope", scope, "anima-core", json.dumps(spec, ensure_ascii=False)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def _try_claude_cli_mcp_remove(scope: str) -> bool:
    exe = shutil.which("claude")
    if not exe:
        return False
    try:
        res = subprocess.run(
            [exe, "mcp", "remove", "--scope", scope, "anima-core"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def install_claude_code(
    *,
    scope: str = "user",
    project_dir: Path | None = None,
    data_dir: Path | None = None,
    mode: str = "uvx",
    python_exe: str | None = None,
    project_root: Path | None = None,
    install_hooks: bool = True,
    install_claude_md: bool = True,
    use_cli_for_mcp: bool = True,
) -> dict[str, Any]:
    """非破坏性幂等安装 Anima Core 到 Claude Code 配置目录。"""
    paths = resolve_claude_paths(scope=scope, project_dir=project_dir)
    paths["claude_dir"].mkdir(parents=True, exist_ok=True)
    resolved_data_dir = (data_dir or DEFAULT_CLAUDE_DATA_DIR).expanduser().resolve()
    py = python_exe or sys.executable

    # 1. MCP Server
    mcp_spec = _build_mcp_server_spec(
        mode=mode, python_exe=py, data_dir=resolved_data_dir, project_root=project_root
    )
    mcp_via_cli = False
    if scope == "user" and use_cli_for_mcp:
        mcp_via_cli = _try_claude_cli_mcp_add(mcp_spec, scope="user")
    if not mcp_via_cli:
        _upsert_mcp_json(paths["mcp_json"], mcp_spec)

    # 2. settings.json (Hooks)
    settings_path = paths["settings_json"]
    hooks_written = False
    if install_hooks:
        existing_settings = settings_path.read_text(encoding="utf-8") if settings_path.exists() else None
        merged = _merge_settings_hooks(
            existing_settings,
            build_claude_hooks_entries(
                mode=mode, python_exe=py, data_dir=resolved_data_dir, project_root=project_root
            ),
        )
        settings_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        hooks_written = True

    # 3. CLAUDE.md
    claude_md_path = paths["claude_md"]
    md_written = False
    if install_claude_md:
        existing_md = claude_md_path.read_text(encoding="utf-8") if claude_md_path.exists() else ""
        rules_text = CLAUDE_MD_RULES.replace("~/.anima-core-claude", str(resolved_data_dir))
        block = f"{CLAUDE_BLOCK_START}\n{rules_text.strip()}\n{CLAUDE_BLOCK_END}\n"
        new_md = _upsert_marked_block(existing_md, block, CLAUDE_BLOCK_START, CLAUDE_BLOCK_END)
        claude_md_path.parent.mkdir(parents=True, exist_ok=True)
        claude_md_path.write_text(new_md, encoding="utf-8")
        md_written = True

    return {
        "scope": scope,
        "claude_dir": str(paths["claude_dir"]),
        "data_dir": str(resolved_data_dir),
        "mcp_registered_via": "claude-cli" if mcp_via_cli else str(paths["mcp_json"]),
        "settings_json": str(settings_path) if hooks_written else None,
        "claude_md": str(claude_md_path) if md_written else None,
        "mode": mode,
    }


def uninstall_claude_code(
    *,
    scope: str = "user",
    project_dir: Path | None = None,
    use_cli_for_mcp: bool = True,
) -> dict[str, Any]:
    """精准移除 Anima Core 写入的 Claude Code 配置块，不破坏用户其余配置。"""
    paths = resolve_claude_paths(scope=scope, project_dir=project_dir)
    updated: list[str] = []

    removed_cli = False
    if scope == "user" and use_cli_for_mcp:
        removed_cli = _try_claude_cli_mcp_remove(scope="user")
    if removed_cli:
        updated.append("claude-cli:mcp")
    elif _remove_mcp_json(paths["mcp_json"]):
        updated.append(str(paths["mcp_json"]))

    settings_path = paths["settings_json"]
    if settings_path.exists():
        old = settings_path.read_text(encoding="utf-8")
        cleaned = _strip_anima_from_settings_hooks(old)
        settings_path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        updated.append(str(settings_path))

    claude_md_path = paths["claude_md"]
    if claude_md_path.exists():
        old = claude_md_path.read_text(encoding="utf-8")
        new = _remove_marked_block(old, CLAUDE_BLOCK_START, CLAUDE_BLOCK_END)
        if new != old:
            claude_md_path.write_text(new, encoding="utf-8")
            updated.append(str(claude_md_path))

    return {"scope": scope, "claude_dir": str(paths["claude_dir"]), "updated_files": updated}
