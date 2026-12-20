"""Claude Code Adapter、插件包结构、无 turn_id 关联与安装/卸载器测试。"""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anima_core.claude_installer import install_claude_code, uninstall_claude_code
from anima_core.config import AnimaConfig
from anima_core.engine import AnimaEngine
from anima_core.hooks.lifecycle import detect_host, run_hook_stage
from anima_core.mcp_server import AnimaMcpServer


def _make_engine(tmp_dir: Path, **cfg_overrides) -> AnimaEngine:
    cfg = AnimaConfig(
        data_dir=tmp_dir,
        embedding_enabled=False,
        auto_download_model=False,
        **cfg_overrides,
    )
    return AnimaEngine(cfg)


class ClaudeCodeAdapterTests(unittest.TestCase):
    def test_detect_host_claude_code_explicit(self) -> None:
        self.assertEqual(detect_host({}, host="claude-code"), "claude-code")
        self.assertEqual(detect_host({}, host="claude"), "claude-code")

    def test_claude_session_prefix_and_turn_correlation_without_turn_id(self) -> None:
        with TemporaryDirectory() as td:
            eng = _make_engine(Path(td), distill_mode="off")
            try:
                # 1. SessionStart
                res_start = run_hook_stage(
                    "session-start",
                    host="claude-code",
                    stdin_stream=io.StringIO(
                        json.dumps({"hook_event_name": "SessionStart", "session_id": "cc-1", "source": "startup"})
                    ),
                    stdout_stream=io.StringIO(),
                    engine=eng,
                    spawn_background=False,
                )
                self.assertEqual(res_start["hookSpecificOutput"]["hookEventName"], "SessionStart")

                # 2. UserPromptSubmit (Claude Code 无 turn_id)
                res_submit = run_hook_stage(
                    "user-prompt-submit",
                    host="claude-code",
                    stdin_stream=io.StringIO(
                        json.dumps(
                            {
                                "hook_event_name": "UserPromptSubmit",
                                "session_id": "cc-1",
                                "prompt": "#animacore daily 记住我喜欢少糖伯爵红茶",
                            }
                        )
                    ),
                    stdout_stream=io.StringIO(),
                    engine=eng,
                    spawn_background=False,
                )
                self.assertEqual(res_submit["hookSpecificOutput"]["hookEventName"], "UserPromptSubmit")
                self.assertIn("codex:" not in res_submit["hookSpecificOutput"]["additionalContext"], [True])
                sess = eng.storage.get_session_state("claude:cc-1")
                self.assertIsNotNone(sess)
                assert sess is not None
                self.assertEqual(sess.scenario, "daily")

                # 3. Stop (无 turn_id，应自动关联刚才 pending 的 hook_turn)
                res_stop = run_hook_stage(
                    "stop",
                    host="claude-code",
                    stdin_stream=io.StringIO(
                        json.dumps(
                            {
                                "hook_event_name": "Stop",
                                "session_id": "cc-1",
                                "last_assistant_message": "Noted. Earl Grey, light sugar.",
                                "stop_hook_active": False,
                            }
                        )
                    ),
                    stdout_stream=io.StringIO(),
                    engine=eng,
                    spawn_background=False,
                )
                self.assertEqual(res_stop, {})
                self.assertIsNone(eng.storage.get_latest_pending_hook_turn("cc-1"))

                # 4. SessionEnd
                res_end = run_hook_stage(
                    "session-end",
                    host="claude-code",
                    stdin_stream=io.StringIO(
                        json.dumps({"hook_event_name": "SessionEnd", "session_id": "cc-1", "reason": "logout"})
                    ),
                    stdout_stream=io.StringIO(),
                    engine=eng,
                    spawn_background=False,
                )
                self.assertEqual(res_end, {})
            finally:
                eng.close()

    def test_mcp_open_workbench_launches_http_for_claude_code(self) -> None:
        with TemporaryDirectory() as td:
            eng = _make_engine(Path(td))
            old_no_open = os.environ.get("ANIMA_WORKBENCH_NO_OPEN")
            old_port = os.environ.get("ANIMA_WORKBENCH_PORT")
            os.environ["ANIMA_WORKBENCH_NO_OPEN"] = "1"
            os.environ["ANIMA_WORKBENCH_PORT"] = "0"
            try:
                srv = AnimaMcpServer(eng)
                try:
                    srv.handle_request(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {"clientInfo": {"name": "claude-code", "version": "2.1.346"}},
                        }
                    )
                    resp = srv.handle_request(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {"name": "anima_open_workbench", "arguments": {"tab": "memories"}},
                        }
                    )
                    assert resp is not None
                    sc = resp["result"]["structuredContent"]
                    self.assertIn("workbench_url", sc)
                    self.assertTrue(sc["workbench_url"].endswith("/?tab=memories"))
                    with urllib.request.urlopen(sc["workbench_url"], timeout=3) as r:
                        self.assertEqual(r.status, 200)
                finally:
                    srv.close()
            finally:
                if old_no_open is None:
                    os.environ.pop("ANIMA_WORKBENCH_NO_OPEN", None)
                else:
                    os.environ["ANIMA_WORKBENCH_NO_OPEN"] = old_no_open
                if old_port is None:
                    os.environ.pop("ANIMA_WORKBENCH_PORT", None)
                else:
                    os.environ["ANIMA_WORKBENCH_PORT"] = old_port
                eng.close()

    def test_claude_installer_idempotent_and_non_destructive(self) -> None:
        with TemporaryDirectory() as td:
            proj = Path(td) / "demo_cc_repo"
            claude_dir = proj / ".claude"
            claude_dir.mkdir(parents=True)
            (claude_dir / "settings.json").write_text(
                json.dumps(
                    {
                        "theme": "dark",
                        "hooks": {
                            "Stop": [{"matcher": "", "hooks": [{"type": "command", "command": "echo keep-me"}]}]
                        },
                    }
                ),
                encoding="utf-8",
            )
            (proj / "CLAUDE.md").write_text("# User Project Guide\n", encoding="utf-8")

            data_dir = Path(td) / "claude-data"
            install_claude_code(
                scope="project",
                project_dir=proj,
                data_dir=data_dir,
                mode="uvx",
                use_cli_for_mcp=False,
            )
            install_claude_code(
                scope="project",
                project_dir=proj,
                data_dir=data_dir,
                mode="uvx",
                use_cli_for_mcp=False,
            )

            settings = json.loads((claude_dir / "settings.json").read_text(encoding="utf-8"))
            self.assertEqual(settings["theme"], "dark")
            self.assertEqual(len(settings["hooks"]["Stop"]), 2)
            self.assertEqual(len(settings["hooks"]["SessionStart"]), 1)
            self.assertEqual(len(settings["hooks"]["UserPromptSubmit"]), 1)
            self.assertEqual(len(settings["hooks"]["SessionEnd"]), 1)
            # 确保 Windows Git Bash 执行 hook 时不会因反斜杠被转义而失败
            self.assertNotIn("\\", settings["hooks"]["SessionStart"][0]["hooks"][0]["command"])

            mcp_obj = json.loads((proj / ".mcp.json").read_text(encoding="utf-8"))
            self.assertIn("anima-core", mcp_obj["mcpServers"])
            self.assertEqual(mcp_obj["mcpServers"]["anima-core"]["env"]["ANIMA_WORKBENCH_PORT"], "8768")

            md = (proj / "CLAUDE.md").read_text(encoding="utf-8")
            self.assertIn("# User Project Guide", md)
            self.assertEqual(md.count("<!-- anima-core:start -->"), 1)

            uninstall_claude_code(scope="project", project_dir=proj, use_cli_for_mcp=False)
            settings_after = json.loads((claude_dir / "settings.json").read_text(encoding="utf-8"))
            self.assertEqual(settings_after["theme"], "dark")
            self.assertEqual(len(settings_after["hooks"]["Stop"]), 1)
            self.assertNotIn("SessionStart", settings_after["hooks"])
            mcp_after = json.loads((proj / ".mcp.json").read_text(encoding="utf-8"))
            self.assertNotIn("anima-core", mcp_after["mcpServers"])
            md_after = (proj / "CLAUDE.md").read_text(encoding="utf-8")
            self.assertIn("# User Project Guide", md_after)
            self.assertNotIn("<!-- anima-core:start -->", md_after)

    def test_claude_plugin_bundle_structure(self) -> None:
        plugin_root = PROJECT_ROOT / "claude-plugin"
        manifest = json.loads((plugin_root / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["name"], "anima-core")
        hooks_obj = json.loads((plugin_root / "hooks" / "hooks.json").read_text(encoding="utf-8"))
        for ev in ("SessionStart", "UserPromptSubmit", "Stop", "SessionEnd"):
            self.assertIn(ev, hooks_obj["hooks"])
        mcp_obj = json.loads((plugin_root / ".mcp.json").read_text(encoding="utf-8"))
        self.assertEqual(mcp_obj["mcpServers"]["anima-core"]["env"]["ANIMA_WORKBENCH_PORT"], "8768")
        self.assertTrue((plugin_root / "skills" / "anima-core" / "SKILL.md").is_file())
        marketplace = json.loads((PROJECT_ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(marketplace["plugins"][0]["source"], "./claude-plugin")


if __name__ == "__main__":
    unittest.main()
