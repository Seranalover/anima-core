"""Unified CLI entry point for Anima Core (MCP server, Antigravity hooks, workbench UI)."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    """Dispatch anima-core subcommands."""
    parser = argparse.ArgumentParser(prog="anima-core", description="Anima Core CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("mcp", help="Run the Anima Core MCP stdio server")

    hook_parser = sub.add_parser("hook", help="Run an Antigravity lifecycle hook")
    hook_parser.add_argument(
        "hook_name",
        choices=("session-start", "pre-invocation", "stop"),
        help="Hook lifecycle stage",
    )

    ui_parser = sub.add_parser("ui", help="Launch the local Anima Core Workbench web UI")
    ui_parser.add_argument("--port", type=int, default=8765, help="Port to bind (default: 8765)")
    ui_parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")

    args = parser.parse_args(argv)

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

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
