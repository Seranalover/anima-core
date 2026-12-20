"""OpenAI Codex CLI 幂等安装/卸载器：合并 config.toml (MCP)、hooks.json 与 AGENTS.md。"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

MCP_BLOCK_START = "# >>> anima-core-mcp:start >>>"
MCP_BLOCK_END = "# <<< anima-core-mcp:end <<<"
AGENTS_BLOCK_START = "<!-- anima-core:start -->"
AGENTS_BLOCK_END = "<!-- anima-core:end -->"
ANIMA_HOOK_MARKER = "anima-core hook"
ANIMA_HOOK_PY_MARKER = "anima_core.cli hook"
ANIMA_HOOK_SCRIPT_MARKER = "codex_hook.py"

DEFAULT_CODEX_DATA_DIR = Path.home() / ".anima-core-codex"

CODEX_AGENTS_RULES = """# Anima Core 行为指南（Codex）

你已挂载 `anima-core` 统一记忆、情感与场景引擎。请遵守以下约定：

1. **场景隔离与会话 ID**：
   - 支持三种场景：`work`（工作学习）、`daily`（日常对话）、`rp`（角色扮演），按会话独立隔离。
   - 在 Codex 中快捷切模式优先使用 `#animacore work|daily|rp [persona_id|none]`（避免 `/` 被 CLI 前端命令拦截），或调用 `anima_switch_mode`。
   - MCP Stdio `tools/call` 不自带宿主 `session_id`；若多窗口并发（工具返回 `CONCURRENT_SESSIONS_AMBIGUOUS` 或注入头含 `[会话=...]`），请从注入头读取 `[会话=...]` 并显式传入 `conversation_id`。
2. **记忆保存与作用域隔离**：
   - 重要约定、偏好与项目经验调用 `anima_save(kind="memory", ...)`：
     - `shared_user` 存纯第三人称客观背景；
     - `shared_work` 存项目/工程知识（默认 `channel="work_protocol"`）；
     - `persona` 存角色专属关系与约定（默认 `channel="private_relation"`）。
   - 仅当工作协议需在 `work` 模式生效时指定 `channel="work_protocol"`。
   - 原话摘录放进 `evidence: [{"type": "turn", "quote": "原话"}]`，不编造；按实声明 `epistemic_type`（`stated` / `agreement` / `inference` / `belief`）。
3. **查询、日记与交接**：
   - 深搜记忆、查日记、查状态统一调用 `anima_query`；准备换新会话继续长任务时调用 `anima_save(kind="handoff", ...)`。
   - 当用户明确要求「打开 Anima Core 工作台」或 "Open the Anima Core Workbench"（或管理 Anima Core 的记忆、人设、情绪、日记、蒸馏配置）时，直接调用 `anima_open_workbench(tab=...)` 自动在本地浏览器拉起工作台并返回可点击链接（不要在用户泛指其他工作台时误触发；如浏览器未自动弹出，可将返回的 `workbench_url` 提供给用户，或提示运行 `anima-core ui --data-dir ~/.anima-core-codex`）。
"""


def resolve_codex_home(scope: str = "user", project_dir: Path | None = None) -> tuple[Path, Path]:
    """返回 (codex_config_dir, agents_md_path)。"""
    if scope == "project":
        root = Path(project_dir or Path.cwd()).expanduser().resolve()
        return root / ".codex", root / "AGENTS.md"
    env_home = os.environ.get("CODEX_HOME", "").strip()
    codex_dir = Path(env_home).expanduser().resolve() if env_home else (Path.home() / ".codex")
    return codex_dir, codex_dir / "AGENTS.md"


def _toml_basic_str(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _build_mcp_toml_block(
    *,
    command: str,
    args: list[str],
    env: dict[str, str],
) -> str:
    args_str = ", ".join(_toml_basic_str(a) for a in args)
    lines = [
        MCP_BLOCK_START,
        "[mcp_servers.anima-core]",
        f"command = {_toml_basic_str(command)}",
        f"args = [{args_str}]",
        "startup_timeout_sec = 30",
        "",
        "[mcp_servers.anima-core.env]",
    ]
    for k, v in env.items():
        lines.append(f"{k} = {_toml_basic_str(v)}")
    lines.append(MCP_BLOCK_END)
    return "\n".join(lines) + "\n"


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


def _build_hook_command(
    stage: str,
    *,
    mode: str,
    python_exe: str,
    data_dir: Path,
    project_root: Path | None = None,
) -> str:
    dd = str(data_dir)
    dd_arg = f'"{dd}"' if " " in dd else dd
    if mode == "python":
        py_arg = f'"{python_exe}"' if " " in python_exe else python_exe
        if project_root is not None:
            wrapper = str((project_root / "scripts" / "codex_hook.py").resolve())
            wr_arg = f'"{wrapper}"' if " " in wrapper else wrapper
            return f"{py_arg} {wr_arg} {stage} --data-dir {dd_arg}"
        return f"{py_arg} -m anima_core.cli hook --host codex {stage} --data-dir {dd_arg}"
    return f"uvx --from anima-core-engine anima-core hook --host codex {stage} --data-dir {dd_arg}"


def build_codex_hooks_entries(
    *,
    mode: str = "uvx",
    python_exe: str | None = None,
    data_dir: Path | None = None,
    project_root: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """构建符合 Codex hooks.json 规范的 4 阶段钩子条目。"""
    py = python_exe or sys.executable
    dd = (data_dir or DEFAULT_CODEX_DATA_DIR).expanduser().resolve()
    return {
        "SessionStart": [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": _build_hook_command(
                            "session-start", mode=mode, python_exe=py, data_dir=dd, project_root=project_root
                        ),
                        "timeout": 20,
                    }
                ]
            }
        ],
        "UserPromptSubmit": [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": _build_hook_command(
                            "user-prompt-submit", mode=mode, python_exe=py, data_dir=dd, project_root=project_root
                        ),
                        "timeout": 15,
                    }
                ]
            }
        ],
        "Stop": [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": _build_hook_command(
                            "stop", mode=mode, python_exe=py, data_dir=dd, project_root=project_root
                        ),
                        "timeout": 15,
                    }
                ]
            }
        ],
        "SessionEnd": [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": _build_hook_command(
                            "session-end", mode=mode, python_exe=py, data_dir=dd, project_root=project_root
                        ),
                        "timeout": 8,
                    }
                ]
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
            if (
                ANIMA_HOOK_MARKER in cmd
                or ANIMA_HOOK_PY_MARKER in cmd
                or ANIMA_HOOK_SCRIPT_MARKER in cmd
            ):
                return True
    return False


def _merge_hooks_json(existing_raw: str | None, anima_entries: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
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


def _strip_anima_from_hooks_json(existing_raw: str) -> dict[str, Any]:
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
    return parsed


def install_codex(
    *,
    scope: str = "user",
    project_dir: Path | None = None,
    data_dir: Path | None = None,
    mode: str = "uvx",
    python_exe: str | None = None,
    project_root: Path | None = None,
    install_hooks: bool = True,
    install_agents_md: bool = True,
) -> dict[str, Any]:
    """非破坏性幂等安装 Anima Core 到 Codex 配置目录。"""
    codex_dir, agents_path = resolve_codex_home(scope=scope, project_dir=project_dir)
    codex_dir.mkdir(parents=True, exist_ok=True)
    resolved_data_dir = (data_dir or DEFAULT_CODEX_DATA_DIR).expanduser().resolve()
    py = python_exe or sys.executable

    env_map: dict[str, str] = {
        "ANIMA_DATA_DIR": str(resolved_data_dir),
        "ANIMA_WORKBENCH_BROWSER": "1",
        "ANIMA_WORKBENCH_PORT": "8767",
        "PYTHONUTF8": "1",
    }
    if mode == "python":
        if project_root is not None:
            env_map["PYTHONPATH"] = str(project_root.resolve())
        mcp_cmd = py
        mcp_args = ["-m", "anima_core.mcp_server"]
    else:
        mcp_cmd = "uvx"
        mcp_args = ["--from", "anima-core-engine", "anima-core", "mcp"]

    # 1. config.toml (MCP)
    config_path = codex_dir / "config.toml"
    existing_cfg = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
    mcp_block = _build_mcp_toml_block(command=mcp_cmd, args=mcp_args, env=env_map)
    new_cfg = _upsert_marked_block(existing_cfg, mcp_block, MCP_BLOCK_START, MCP_BLOCK_END)
    config_path.write_text(new_cfg, encoding="utf-8")

    # 2. hooks.json
    hooks_path = codex_dir / "hooks.json"
    hooks_written = False
    if install_hooks:
        existing_hooks = hooks_path.read_text(encoding="utf-8") if hooks_path.exists() else None
        merged = _merge_hooks_json(
            existing_hooks,
            build_codex_hooks_entries(
                mode=mode, python_exe=py, data_dir=resolved_data_dir, project_root=project_root
            ),
        )
        hooks_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        hooks_written = True

    # 3. AGENTS.md
    agents_written = False
    if install_agents_md:
        existing_agents = agents_path.read_text(encoding="utf-8") if agents_path.exists() else ""
        rules_text = CODEX_AGENTS_RULES.replace("~/.anima-core-codex", str(resolved_data_dir))
        block = f"{AGENTS_BLOCK_START}\n{rules_text.strip()}\n{AGENTS_BLOCK_END}\n"
        new_agents = _upsert_marked_block(existing_agents, block, AGENTS_BLOCK_START, AGENTS_BLOCK_END)
        agents_path.parent.mkdir(parents=True, exist_ok=True)
        agents_path.write_text(new_agents, encoding="utf-8")
        agents_written = True

    return {
        "scope": scope,
        "codex_dir": str(codex_dir),
        "data_dir": str(resolved_data_dir),
        "config_toml": str(config_path),
        "hooks_json": str(hooks_path) if hooks_written else None,
        "agents_md": str(agents_path) if agents_written else None,
        "mode": mode,
    }


def uninstall_codex(
    *,
    scope: str = "user",
    project_dir: Path | None = None,
) -> dict[str, Any]:
    """精准移除 Anima Core 写入的 Codex 配置块，不破坏用户其余配置。"""
    codex_dir, agents_path = resolve_codex_home(scope=scope, project_dir=project_dir)
    removed: list[str] = []

    config_path = codex_dir / "config.toml"
    if config_path.exists():
        old = config_path.read_text(encoding="utf-8")
        new = _remove_marked_block(old, MCP_BLOCK_START, MCP_BLOCK_END)
        if new != old:
            config_path.write_text(new, encoding="utf-8")
            removed.append(str(config_path))

    hooks_path = codex_dir / "hooks.json"
    if hooks_path.exists():
        old = hooks_path.read_text(encoding="utf-8")
        cleaned = _strip_anima_from_hooks_json(old)
        hooks_path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        removed.append(str(hooks_path))

    if agents_path.exists():
        old = agents_path.read_text(encoding="utf-8")
        new = _remove_marked_block(old, AGENTS_BLOCK_START, AGENTS_BLOCK_END)
        if new != old:
            agents_path.write_text(new, encoding="utf-8")
            removed.append(str(agents_path))

    return {"scope": scope, "codex_dir": str(codex_dir), "updated_files": removed}
