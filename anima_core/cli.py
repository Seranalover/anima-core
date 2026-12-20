"""Unified CLI entry point for Anima Core (MCP server, lifecycle hooks, installers, workbench UI)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Dispatch anima-core subcommands."""
    parser = argparse.ArgumentParser(prog="anima-core", description="Anima Core CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    mcp_parser = sub.add_parser("mcp", help="Run the Anima Core MCP stdio server")
    mcp_parser.add_argument("--data-dir", type=str, default=None, help="Override Anima data directory")

    hook_parser = sub.add_parser("hook", help="Run a host lifecycle hook (Antigravity / Codex / Claude Code)")
    hook_parser.add_argument(
        "hook_name",
        choices=("session-start", "pre-invocation", "user-prompt-submit", "stop", "session-end"),
        help="Hook lifecycle stage",
    )
    hook_parser.add_argument(
        "--host",
        choices=("auto", "antigravity", "codex", "claude-code"),
        default="auto",
        help="Host hook wire protocol (default: auto)",
    )
    hook_parser.add_argument("--data-dir", type=str, default=None, help="Override Anima data directory")

    install_parser = sub.add_parser("install", help="Install or uninstall Anima Core for a host")
    install_parser.add_argument("target", choices=("codex", "claude-code"), help="Target host to configure")
    install_parser.add_argument("--scope", choices=("user", "project"), default="user")
    install_parser.add_argument("--project-dir", type=str, default=None)
    install_parser.add_argument("--data-dir", type=str, default=None, help="Override isolated Anima data directory")
    install_parser.add_argument("--mode", choices=("uvx", "python"), default="uvx")
    install_parser.add_argument("--no-hooks", action="store_true", help="Skip writing hooks config")
    install_parser.add_argument("--no-agents-md", action="store_true", help="Skip updating AGENTS.md / CLAUDE.md")
    install_parser.add_argument("--uninstall", action="store_true", help="Remove Anima Core entries from host config")

    ui_parser = sub.add_parser("ui", help="Launch the local Anima Core Workbench web UI")
    ui_parser.add_argument("--port", type=int, default=8765, help="Port to bind (default: 8765)")
    ui_parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    ui_parser.add_argument("--data-dir", type=str, default=None, help="Override Anima data directory")

    bridge_parser = sub.add_parser("bridge", help="Run persistent NDJSON stdio bridge for external hosts (e.g. DSH)")
    bridge_parser.add_argument("--data-dir", type=str, default=None, help="Override Anima data directory")
    bridge_parser.add_argument(
        "--readonly-lume-sync",
        action="store_true",
        help="Read-only import missing personas/memories from ~/.dsh/storages/lume_persona_identity.json",
    )
    bridge_parser.add_argument(
        "--web-port",
        type=int,
        default=None,
        help="Also serve the embedded Workbench web UI on this loopback port (0 = ephemeral)",
    )

    args = parser.parse_args(argv)
    resolved_data_dir: Path | None = None
    if getattr(args, "data_dir", None):
        resolved_data_dir = Path(args.data_dir).expanduser().resolve()
        os.environ["ANIMA_DATA_DIR"] = str(resolved_data_dir)

    if args.command == "mcp":
        from anima_core.mcp_server import main as mcp_main

        mcp_main()
        return 0

    if args.command == "hook":
        from anima_core.hooks.lifecycle import run_hook_stage

        run_hook_stage(args.hook_name, host=args.host)
        return 0

    if args.command == "install":
        import json as _json

        proj = Path(args.project_dir) if args.project_dir else None
        if args.target == "claude-code":
            from anima_core.claude_installer import install_claude_code, uninstall_claude_code

            if args.uninstall:
                res = uninstall_claude_code(scope=args.scope, project_dir=proj)
            else:
                res = install_claude_code(
                    scope=args.scope,
                    project_dir=proj,
                    data_dir=resolved_data_dir,
                    mode=args.mode,
                    install_hooks=not args.no_hooks,
                    install_claude_md=not args.no_agents_md,
                )
        else:
            from anima_core.codex_installer import install_codex, uninstall_codex

            if args.uninstall:
                res = uninstall_codex(scope=args.scope, project_dir=proj)
            else:
                res = install_codex(
                    scope=args.scope,
                    project_dir=proj,
                    data_dir=resolved_data_dir,
                    mode=args.mode,
                    install_hooks=not args.no_hooks,
                    install_agents_md=not args.no_agents_md,
                )
        print(_json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "ui":
        import webbrowser

        from anima_core.web_ui import create_http_server

        server = create_http_server(port=args.port)
        actual_port = server.server_address[1]
        url = f"http://127.0.0.1:{actual_port}/"
        print(f"Anima Core Web UI listening at {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.anima_engine.close()  # type: ignore[attr-defined]
        return 0

    if args.command == "bridge":
        from anima_core.bridge import run_stdio_bridge

        return run_stdio_bridge(
            data_dir=resolved_data_dir,
            readonly_lume_sync=bool(args.readonly_lume_sync),
            web_port=args.web_port,
        )

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
