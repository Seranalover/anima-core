"""Unified CLI entry point for Anima Core (MCP server, Antigravity hooks, workbench UI)."""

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

    hook_parser = sub.add_parser("hook", help="Run an Antigravity lifecycle hook")
    hook_parser.add_argument(
        "hook_name",
        choices=("session-start", "pre-invocation", "stop"),
        help="Hook lifecycle stage",
    )
    hook_parser.add_argument("--data-dir", type=str, default=None, help="Override Anima data directory")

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
        if args.hook_name == "session-start":
            from anima_core.hooks.session_start import main as hook_main
        elif args.hook_name == "pre-invocation":
            from anima_core.hooks.pre_invocation import main as hook_main
        else:
            from anima_core.hooks.stop import main as hook_main
        hook_main()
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
