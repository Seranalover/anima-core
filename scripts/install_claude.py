"""本地源码快捷安装脚本：将 Anima Core 安装/卸载到 Anthropic Claude Code。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anima_core.claude_installer import DEFAULT_CLAUDE_DATA_DIR, install_claude_code, uninstall_claude_code


def _default_python_exe(project_root: Path) -> str:
    venv_py = project_root / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        return str(venv_py)
    venv_unix = project_root / ".venv" / "bin" / "python"
    if venv_unix.exists():
        return str(venv_unix)
    return sys.executable


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install or uninstall Anima Core for Anthropic Claude Code")
    parser.add_argument("--scope", choices=("user", "project"), default="user")
    parser.add_argument("--project-dir", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_CLAUDE_DATA_DIR))
    parser.add_argument("--mode", choices=("python", "uvx"), default="python")
    parser.add_argument("--no-hooks", action="store_true")
    parser.add_argument("--no-claude-md", action="store_true")
    parser.add_argument("--no-cli", action="store_true")
    parser.add_argument("--uninstall", action="store_true")
    args = parser.parse_args(argv)

    proj = Path(args.project_dir) if args.project_dir else None
    if args.uninstall:
        res = uninstall_claude_code(
            scope=args.scope,
            project_dir=proj,
            use_cli_for_mcp=not args.no_cli,
        )
    else:
        res = install_claude_code(
            scope=args.scope,
            project_dir=proj,
            data_dir=Path(args.data_dir),
            mode=args.mode,
            python_exe=_default_python_exe(PROJECT_ROOT),
            project_root=PROJECT_ROOT,
            install_hooks=not args.no_hooks,
            install_claude_md=not args.no_claude_md,
            use_cli_for_mcp=not args.no_cli,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
