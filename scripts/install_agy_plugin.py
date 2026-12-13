"""把 anima-core 打包安装到 Antigravity 全局插件目录 (~/.gemini/config/plugins/anima-core)。"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_DEST = Path.home() / ".gemini" / "config" / "plugins" / "anima-core"


def _default_python_exe(project_root: Path) -> str:
    venv_py = project_root / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        return str(venv_py)
    venv_unix = project_root / ".venv" / "bin" / "python"
    if venv_unix.exists():
        return str(venv_unix)
    return sys.executable


def build_plugin_files(dest_dir: Path, project_root: Path = PROJECT_ROOT, python_exe: str | None = None) -> None:
    py = python_exe or _default_python_exe(project_root)
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "rules").mkdir(parents=True, exist_ok=True)

    manifest_src = project_root / "plugin.json"
    if not manifest_src.exists():
        manifest_src = project_root / "plugin" / "plugin.json"
    rules_src = project_root / "rules" / "AGENTS.md"
    if not rules_src.exists():
        rules_src = project_root / "plugin" / "rules" / "AGENTS.md"

    shutil.copy2(manifest_src, dest_dir / "plugin.json")
    shutil.copy2(rules_src, dest_dir / "rules" / "AGENTS.md")
    assets_src = project_root / "assets"
    if assets_src.is_dir():
        shutil.copytree(assets_src, dest_dir / "assets", dirs_exist_ok=True)

    data_dir = str(project_root.parent / ".anima-core")
    mcp_cfg = {
        "mcpServers": {
            "anima-core": {
                "command": py,
                "args": ["-m", "anima_core.mcp_server"],
                "env": {
                    "PYTHONPATH": str(project_root),
                    "ANIMA_DATA_DIR": data_dir,
                    "PYTHONUTF8": "1",
                },
            }
        }
    }
    (dest_dir / "mcp_config.json").write_text(
        json.dumps(mcp_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def _hook_cmd(script_name: str) -> str:
        script_path = str(project_root / "hooks" / script_name)
        py_arg = f'"{py}"' if " " in py else py
        sc_arg = f'"{script_path}"' if " " in script_path else script_path
        return f"{py_arg} {sc_arg}"

    hooks_cfg = {
        "anima-memory-and-persona": {
            "SessionStart": [
                {
                    "type": "command",
                    "command": _hook_cmd("session_start.py"),
                    "timeout": 10,
                }
            ],
            "PreInvocation": [
                {
                    "type": "command",
                    "command": _hook_cmd("pre_invocation.py"),
                    "timeout": 10,
                }
            ],
            "Stop": [
                {
                    "type": "command",
                    "command": _hook_cmd("stop.py"),
                    "timeout": 8,
                }
            ],
        }
    }
    (dest_dir / "hooks.json").write_text(
        json.dumps(hooks_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    build_plugin_files(PLUGIN_DEST)
    print(f"Installed Antigravity plugin to: {PLUGIN_DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
