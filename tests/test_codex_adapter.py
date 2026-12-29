"""Codex Adapter、统一生命周期编排、SQLite Turn/Distill 持久化与安装器测试。"""

from __future__ import annotations

import io
import json
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anima_core.codex_installer import install_codex, uninstall_codex
from anima_core.config import AnimaConfig
from anima_core.distiller import drain_distill_jobs
from anima_core.engine import AnimaEngine
from anima_core.hooks.lifecycle import detect_host, extract_latest_messages_from_transcript_file, run_hook_stage


def _make_engine(tmp_dir: Path, **cfg_overrides) -> AnimaEngine:
    cfg = AnimaConfig(
        data_dir=tmp_dir,
        embedding_enabled=False,
        auto_download_model=False,
        **cfg_overrides,
    )
    return AnimaEngine(cfg)


class CodexAdapterTests(unittest.TestCase):
    def test_escaped_mode_command_switches_only_at_start_of_codex_prompt(self) -> None:
        with TemporaryDirectory() as td:
            eng = _make_engine(Path(td), default_scenario="daily")
            try:
                eng.upsert_persona(persona_id="gpt", display_name="GPT", prompt_text="测试人设")
                cases = [
                    ("codex", r"\#animacore rp gpt 请只回复 OK。", "rp"),
                    ("codex", r"说明 \#animacore rp gpt", "daily"),
                    ("codex", r"\#animacore rpg gpt", "daily"),
                    ("codex", r"\\#animacore rp gpt", "daily"),
                    ("claude-code", r"\#animacore rp gpt", "daily"),
                ]
                for index, (host, prompt, expected_scenario) in enumerate(cases):
                    with self.subTest(host=host, prompt=prompt):
                        session_id = f"escaped-command-{index}"
                        output = run_hook_stage(
                            "user-prompt-submit",
                            host=host,
                            stdin_stream=io.StringIO(json.dumps({
                                "session_id": session_id, "turn_id": "first-turn", "prompt": prompt,
                            })),
                            stdout_stream=io.StringIO(),
                            engine=eng,
                            spawn_background=False,
                        )
                        host_prefix = "codex" if host == "codex" else "claude"
                        context = eng.status_summary(conversation_id=f"{host_prefix}:{session_id}")
                        self.assertEqual(context["scenario"], expected_scenario)
                        if expected_scenario == "rp":
                            self.assertEqual(context["active_persona"], "gpt")
                            self.assertIn("已切换至 scenario=rp", output["hookSpecificOutput"]["additionalContext"])
                        captured = eng.storage.get_hook_turn(session_id, "first-turn")
                        self.assertEqual(captured["user_prompt"], prompt)
            finally:
                eng.close()

    def test_transcript_default_reads_legacy_sender_format(self) -> None:
        with TemporaryDirectory() as td:
            transcript = Path(td) / "legacy.jsonl"
            transcript.write_text(
                json.dumps({"sender": "user", "text": "旧格式问题"}) + "\n"
                + json.dumps({"sender": "assistant", "content": ["旧格式回答"]}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                extract_latest_messages_from_transcript_file(str(transcript)),
                ("旧格式问题", "旧格式回答"),
            )

    def test_codex_mixed_user_message_keeps_only_user_text(self) -> None:
        with TemporaryDirectory() as td:
            transcript = Path(td) / "mixed-content.jsonl"
            boundary = {"type": "turn_context", "payload": {"turn_id": "turn-1"}}
            for context_first in (True, False):
                with self.subTest(context_first=context_first):
                    user = [{"type": "input_text", "text": "这是用户的真实问题"}]
                    context = [
                        {"type": "input_text", "text": "# AGENTS.md instructions\n工作区说明"},
                        {"type": "input_text", "text": "  <environment_context>工作目录</environment_context>"},
                    ]
                    message = {"type": "response_item", "payload": {
                        "type": "message", "role": "user",
                        "content": context + user if context_first else user + context,
                    }}
                    transcript.write_text(
                        "".join(json.dumps(row) + "\n" for row in [boundary, message]), encoding="utf-8",
                    )
                    self.assertEqual(
                        extract_latest_messages_from_transcript_file(str(transcript), host="codex", turn_id="turn-1"),
                        ("这是用户的真实问题", None),
                    )

    def test_codex_truncated_transcript_requires_turn_evidence(self) -> None:
        with TemporaryDirectory() as td:
            transcript = Path(td) / "truncated.jsonl"
            rows = [
                {"type": "event_msg", "payload": {"type": "task_started", "turn_id": "other"}},
                {"type": "response_item", "payload": {"type": "function_call_output", "output": "x" * 140_000}},
                {"type": "response_item", "payload": {"type": "message", "role": "user",
                                                     "content": "不能确认属于哪一轮"}},
                {"type": "response_item", "payload": {"type": "message", "role": "assistant",
                                                     "content": "同样不能绑定的回复"}},
            ]
            transcript.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            for turn_id in ("wanted", None):
                with self.subTest(turn_id=turn_id):
                    self.assertEqual(
                        extract_latest_messages_from_transcript_file(str(transcript), host="codex", turn_id=turn_id),
                        (None, None),
                    )

            tagged_messages = [
                {"type": "event_msg", "payload": {"type": "user_message", "turn_id": "wanted",
                                                 "message": "带回合 ID 的问题"}},
                {"type": "event_msg", "payload": {"type": "agent_message", "turn_id": "wanted",
                                                 "message": "带回合 ID 的回答"}},
                {"type": "response_item", "payload": {"type": "message", "role": "assistant",
                                                     "content": "不能覆盖已经确认的回答"}},
            ]
            with transcript.open("a", encoding="utf-8") as handle:
                handle.writelines(json.dumps(row) + "\n" for row in tagged_messages)
            self.assertEqual(
                extract_latest_messages_from_transcript_file(str(transcript), host="codex", turn_id="wanted"),
                ("带回合 ID 的问题", "带回合 ID 的回答"),
            )

    def test_codex_transcript_boundaries_and_explicit_input(self) -> None:
        with TemporaryDirectory() as td:
            transcript = Path(td) / "turns.jsonl"
            rows = [
                {"type": "turn_context", "payload": {"turn_id": "old"}},
                {"type": "event_msg", "payload": {"type": "user_message", "message": "上一轮"}},
                {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": "旧回复"}},
                {"type": "event_msg", "payload": {"type": "task_started", "turn_id": "new"}},
                {"type": "response_item", "payload": {"type": "message", "role": "user",
                                                      "content": "<environment_context>cwd</environment_context>"}},
            ]

            def read_turn():
                transcript.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                return extract_latest_messages_from_transcript_file(str(transcript), host="codex", turn_id="new")

            self.assertEqual(read_turn(), (None, None))
            rows.append({"type": "event_msg", "payload": {"type": "user_message", "message": "如何修改 AGENTS.md？"}})
            self.assertEqual(read_turn(), ("如何修改 AGENTS.md？", None))
            pasted_text = "# AGENTS.md instructions\n请点评我粘贴的这段内容。"
            rows.extend([
                {"type": "event_msg", "payload": {"type": "item_completed", "turn_id": "new", "item": {
                    "type": "UserMessage", "content": [{"type": "text", "text": pasted_text}],
                }}},
                {"type": "event_msg", "payload": {"type": "item_completed", "turn_id": "new", "item": {
                    "type": "UserMessage", "content": [{"type": "text", "text": ""}],
                }}},
                {"type": "event_msg", "payload": {"type": "item_completed", "turn_id": "new", "item": {
                    "type": "AgentMessage", "content": [{"type": "Text", "text": "本轮回答"}],
                }}},
            ])
            self.assertEqual(read_turn(), (pasted_text, "本轮回答"))
            self.assertEqual(
                extract_latest_messages_from_transcript_file(str(transcript), host="codex", turn_id="other"),
                (None, None),
            )

    def test_detect_host_auto_preserves_antigravity_default(self) -> None:
        self.assertEqual(detect_host({}), "antigravity")
        self.assertEqual(detect_host({"conversationId": "c1", "invocationNum": 0}), "antigravity")
        self.assertEqual(detect_host({"session_id": "s1", "hook_event_name": "SessionStart"}), "codex")
        self.assertEqual(detect_host({"prompt": "hi"}), "codex")
        self.assertEqual(detect_host({"conversationId": "c1"}, host="codex"), "codex")

    def test_session_start_sources_and_compact_isolation(self) -> None:
        with TemporaryDirectory() as td:
            eng = _make_engine(Path(td))
            try:
                eng.remember("用户偏好精简直接的技术回答", scope="shared_user", tier="core", channel="work_protocol")
                eng.save_handoff(
                    "交接测试：正在推进 Codex 适配",
                    reason="context full",
                    conversation_id="codex:other-sess",
                )

                # startup: 应含交接单 + hookSpecificOutput(SessionStart)
                out_startup = io.StringIO()
                res_startup = run_hook_stage(
                    "session-start",
                    host="codex",
                    stdin_stream=io.StringIO(
                        json.dumps({"hook_event_name": "SessionStart", "session_id": "s1", "source": "startup"})
                    ),
                    stdout_stream=out_startup,
                    engine=eng,
                    spawn_background=False,
                )
                self.assertEqual(res_startup["hookSpecificOutput"]["hookEventName"], "SessionStart")
                ctx_startup = res_startup["hookSpecificOutput"]["additionalContext"]
                self.assertIn("交接测试", ctx_startup)

                # compact: 绝不当作新会话，含压缩恢复锚点，不含跨窗口交接单
                out_compact = io.StringIO()
                res_compact = run_hook_stage(
                    "session-start",
                    host="codex",
                    stdin_stream=io.StringIO(
                        json.dumps({"hook_event_name": "SessionStart", "session_id": "s1", "source": "compact"})
                    ),
                    stdout_stream=out_compact,
                    engine=eng,
                    spawn_background=False,
                )
                self.assertEqual(res_compact["hookSpecificOutput"]["hookEventName"], "SessionStart")
                ctx_compact = res_compact["hookSpecificOutput"]["additionalContext"]
                self.assertIn("上下文压缩恢复", ctx_compact)
                self.assertNotIn("交接测试", ctx_compact)
            finally:
                eng.close()

    def test_user_prompt_submit_mode_switch_and_turn_capture_idempotency(self) -> None:
        with TemporaryDirectory() as td:
            eng = _make_engine(Path(td), distill_mode="auto", auto_capture_memories=True)
            try:
                # 1. UserPromptSubmit 写入 hook_turns + #animacore 切模式
                res_submit = run_hook_stage(
                    "user-prompt-submit",
                    host="codex",
                    stdin_stream=io.StringIO(
                        json.dumps(
                            {
                                "hook_event_name": "UserPromptSubmit",
                                "session_id": "sess-1",
                                "turn_id": "turn-1",
                                "prompt": "#animacore work none 我决定以后统一用 pytest 跑回归测试",
                            }
                        )
                    ),
                    stdout_stream=io.StringIO(),
                    engine=eng,
                    spawn_background=False,
                )
                self.assertEqual(res_submit["hookSpecificOutput"]["hookEventName"], "UserPromptSubmit")
                self.assertIn("钩子自动切换", res_submit["hookSpecificOutput"]["additionalContext"])

                turn_row = eng.storage.get_hook_turn("sess-1", "turn-1")
                self.assertIsNotNone(turn_row)
                assert turn_row is not None
                self.assertEqual(turn_row["turn_status"], "pending")

                # 2. Stop 优先读缓存 prompt + 原生 last_assistant_message，且严格返回 {}
                res_stop = run_hook_stage(
                    "stop",
                    host="codex",
                    stdin_stream=io.StringIO(
                        json.dumps(
                            {
                                "hook_event_name": "Stop",
                                "session_id": "sess-1",
                                "turn_id": "turn-1",
                                "last_assistant_message": "明白，后续统一走 pytest。",
                                "stop_hook_active": False,
                            }
                        )
                    ),
                    stdout_stream=io.StringIO(),
                    engine=eng,
                    spawn_background=False,
                )
                self.assertEqual(res_stop, {})

                captured = eng.storage.get_hook_turn("sess-1", "turn-1")
                assert captured is not None
                self.assertEqual(captured["turn_status"], "captured")
                self.assertEqual(captured["prompt_source"], "hook_cache")
                self.assertEqual(captured["assistant_output"], "明白，后续统一走 pytest。")

                # 3. 同一 (session_id, turn_id) 二次 Stop 必须幂等跳过
                res_stop_dup = run_hook_stage(
                    "stop",
                    host="codex",
                    stdin_stream=io.StringIO(
                        json.dumps(
                            {
                                "hook_event_name": "Stop",
                                "session_id": "sess-1",
                                "turn_id": "turn-1",
                                "last_assistant_message": "重复触发",
                                "stop_hook_active": False,
                            }
                        )
                    ),
                    stdout_stream=io.StringIO(),
                    engine=eng,
                    spawn_background=False,
                )
                self.assertEqual(res_stop_dup, {})
                still_same = eng.storage.get_hook_turn("sess-1", "turn-1")
                assert still_same is not None
                self.assertEqual(still_same["assistant_output"], "明白，后续统一走 pytest。")
            finally:
                eng.close()

    def test_stop_ignores_desktop_context_and_tool_output(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            eng = _make_engine(root)
            transcript = root / "desktop.jsonl"
            rows = [
                {"type": "event_msg", "payload": {"type": "task_started", "turn_id": "current"}},
                {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "# AGENTS.md instructions\n<INSTRUCTIONS>请记住规则</INSTRUCTIONS>"},
                    {"type": "input_text", "text": "<environment_context>cwd</environment_context>"},
                ]}},
                {"type": "response_item", "payload": {"type": "function_call_output", "output": "请记住工具输出"}},
                {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": "OK"}},
            ]
            transcript.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            try:
                run_hook_stage(
                    "stop", host="codex", engine=eng, spawn_background=False,
                    stdin_stream=io.StringIO(json.dumps({
                        "session_id": "desktop", "turn_id": "current", "transcript_path": str(transcript),
                    })),
                    stdout_stream=io.StringIO(),
                )
                self.assertIsNone(eng.storage.get_hook_turn("desktop", "current"))
            finally:
                eng.close()

    def test_stop_active_guard_and_transcript_fallback(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            transcript = root / "transcript.jsonl"
            transcript.write_text(
                json.dumps({"type": "turn_context", "payload": {"turn_id": "t-fb"}}) + "\n"
                + json.dumps({"role": "user", "content": "请记住我的项目部署在 Linux 服务器上"}) + "\n"
                + json.dumps({"role": "assistant", "content": "已记录你的部署环境。"}) + "\n",
                encoding="utf-8",
            )
            eng = _make_engine(root)
            try:
                # stop_hook_active=True 应跳过
                run_hook_stage(
                    "stop",
                    host="codex",
                    stdin_stream=io.StringIO(
                        json.dumps(
                            {
                                "hook_event_name": "Stop",
                                "session_id": "sess-guard",
                                "turn_id": "t-guard",
                                "stop_hook_active": True,
                                "transcript_path": str(transcript),
                            }
                        )
                    ),
                    stdout_stream=io.StringIO(),
                    engine=eng,
                    spawn_background=False,
                )
                self.assertIsNone(eng.storage.get_hook_turn("sess-guard", "t-guard"))

                # 无缓存且无 prompt 时，降级使用 transcript_path 恢复
                run_hook_stage(
                    "stop",
                    host="codex",
                    stdin_stream=io.StringIO(
                        json.dumps(
                            {
                                "hook_event_name": "Stop",
                                "session_id": "sess-fb",
                                "turn_id": "t-fb",
                                "stop_hook_active": False,
                                "transcript_path": str(transcript),
                            }
                        )
                    ),
                    stdout_stream=io.StringIO(),
                    engine=eng,
                    spawn_background=False,
                )
                fb_row = eng.storage.get_hook_turn("sess-fb", "t-fb")
                assert fb_row is not None
                self.assertEqual(fb_row["prompt_source"], "transcript_fallback")
                self.assertIn("Linux", fb_row["user_prompt"])
                self.assertIn("部署环境", fb_row["assistant_output"])
            finally:
                eng.close()

    def test_session_end_preserves_captured_and_prunes_expired(self) -> None:
        with TemporaryDirectory() as td:
            eng = _make_engine(Path(td))
            try:
                old_ts = time.time() - 10 * 86400
                eng.storage.capture_hook_turn_end(
                    "old-sess",
                    "old-turn",
                    user_prompt="旧轮次",
                    assistant_output="旧回复",
                    now=old_ts,
                )
                eng.storage.record_hook_turn_start("cur-sess", "t-pending", "未完成轮次")
                eng.storage.capture_hook_turn_end(
                    "cur-sess",
                    "t-done",
                    user_prompt="已完成轮次",
                    assistant_output="已完成回复",
                )

                res_end = run_hook_stage(
                    "session-end",
                    host="codex",
                    stdin_stream=io.StringIO(
                        json.dumps({"hook_event_name": "SessionEnd", "session_id": "cur-sess", "reason": "exit"})
                    ),
                    stdout_stream=io.StringIO(),
                    engine=eng,
                    spawn_background=False,
                )
                self.assertEqual(res_end, {})
                # 过期旧记录被 TTL 清理
                self.assertIsNone(eng.storage.get_hook_turn("old-sess", "old-turn"))
                # 当前会话已捕获记录被保留
                kept = eng.storage.get_hook_turn("cur-sess", "t-done")
                assert kept is not None
                self.assertEqual(kept["turn_status"], "captured")
                # 遗留 pending 被标记 abandoned
                abandoned = eng.storage.get_hook_turn("cur-sess", "t-pending")
                assert abandoned is not None
                self.assertEqual(abandoned["turn_status"], "abandoned")
            finally:
                eng.close()

    def test_distill_job_persistence_retry_and_stale_recovery(self) -> None:
        with TemporaryDirectory() as td:
            eng = _make_engine(Path(td), distill_mode="off")
            try:
                now_ts = time.time()
                jid = eng.storage.enqueue_distill_job(
                    "s-dj",
                    "t-dj",
                    conversation_id="codex:s-dj",
                    user_prompt="请记住我平时喜欢喝无糖乌龙茶",
                    assistant_output="记下了。",
                    max_attempts=2,
                    now=now_ts - 600,
                )
                self.assertIsNotNone(jid)
                assert jid is not None
                # 幂等去重：同 (session_id, turn_id) 再次入队应返回 None
                dup = eng.storage.enqueue_distill_job(
                    "s-dj",
                    "t-dj",
                    conversation_id="codex:s-dj",
                    user_prompt="重复",
                    now=now_ts,
                )
                self.assertIsNone(dup)

                # 模拟抢占后 worker 崩溃变成僵尸 running
                claimed = eng.storage.claim_next_distill_job(job_id=jid, now=now_ts - 600)
                self.assertIsNotNone(claimed)
                recovered = eng.storage.recover_stale_distill_jobs(lease_seconds=300, now=now_ts)
                self.assertEqual(recovered, 1)
                after_rec = eng.storage.get_distill_job(jid)
                assert after_rec is not None
                self.assertEqual(after_rec["status"], "failed")

                # drain 消费成功
                summary = drain_distill_jobs(eng, job_id=jid)
                self.assertEqual(summary["succeeded"], 1)
                done_job = eng.storage.get_distill_job(jid)
                assert done_job is not None
                self.assertEqual(done_job["status"], "done")
            finally:
                eng.close()

    def test_antigravity_auto_compatibility(self) -> None:
        with TemporaryDirectory() as td:
            eng = _make_engine(Path(td))
            try:
                res = run_hook_stage(
                    "session-start",
                    host="auto",
                    stdin_stream=io.StringIO(json.dumps({"conversationId": "agy-conv-1"})),
                    stdout_stream=io.StringIO(),
                    engine=eng,
                    spawn_background=False,
                )
                self.assertIn("injectSteps", res)
                self.assertIn("terminationBehavior", res)
                self.assertNotIn("hookSpecificOutput", res)
            finally:
                eng.close()

    def test_codex_installer_idempotent_and_non_destructive(self) -> None:
        with TemporaryDirectory() as td:
            proj = Path(td) / "demo_repo"
            codex_dir = proj / ".codex"
            codex_dir.mkdir(parents=True)
            (codex_dir / "config.toml").write_text('model = "gpt-test"\n', encoding="utf-8")
            (codex_dir / "hooks.json").write_text(
                json.dumps({"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "echo user"}]}]}}),
                encoding="utf-8",
            )
            (proj / "AGENTS.md").write_text("# User Repo Rules\n", encoding="utf-8")

            data_dir = Path(td) / "isolated-data"
            install_codex(scope="project", project_dir=proj, data_dir=data_dir, mode="uvx")
            # 二次安装保持幂等
            install_codex(scope="project", project_dir=proj, data_dir=data_dir, mode="uvx")

            cfg_text = (codex_dir / "config.toml").read_text(encoding="utf-8")
            self.assertIn('model = "gpt-test"', cfg_text)
            self.assertEqual(cfg_text.count("[mcp_servers.anima-core]"), 1)

            hooks_obj = json.loads((codex_dir / "hooks.json").read_text(encoding="utf-8"))
            self.assertEqual(len(hooks_obj["hooks"]["Stop"]), 2)
            self.assertEqual(len(hooks_obj["hooks"]["SessionStart"]), 1)
            self.assertEqual(len(hooks_obj["hooks"]["UserPromptSubmit"]), 1)
            self.assertEqual(len(hooks_obj["hooks"]["SessionEnd"]), 1)

            agents_text = (proj / "AGENTS.md").read_text(encoding="utf-8")
            self.assertIn("# User Repo Rules", agents_text)
            self.assertEqual(agents_text.count("<!-- anima-core:start -->"), 1)

            # 卸载应精准移除 anima-core 区块，保留用户原有内容
            uninstall_codex(scope="project", project_dir=proj)
            cfg_after = (codex_dir / "config.toml").read_text(encoding="utf-8")
            self.assertIn('model = "gpt-test"', cfg_after)
            self.assertNotIn("[mcp_servers.anima-core]", cfg_after)
            hooks_after = json.loads((codex_dir / "hooks.json").read_text(encoding="utf-8"))
            self.assertEqual(len(hooks_after["hooks"]["Stop"]), 1)
            self.assertNotIn("SessionStart", hooks_after["hooks"])
            agents_after = (proj / "AGENTS.md").read_text(encoding="utf-8")
            self.assertIn("# User Repo Rules", agents_after)
            self.assertNotIn("<!-- anima-core:start -->", agents_after)

    def test_public_codex_plugin_bundle_structure(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        plugin_root = repo_root / "codex-plugin"
        manifest = json.loads((plugin_root / ".codex-plugin" / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["name"], "anima-core")
        self.assertEqual(manifest["mcpServers"], "./.mcp.json")
        self.assertTrue((plugin_root / ".mcp.json").is_file())
        self.assertTrue((plugin_root / "skills" / "anima-core" / "SKILL.md").is_file())
        # 公共插件版严禁包含生命周期 hooks
        self.assertFalse((plugin_root / "hooks.json").exists())
        self.assertFalse((plugin_root / "hooks" / "hooks.json").exists())

        marketplace = json.loads((repo_root / ".agents" / "plugins" / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(marketplace["plugins"][0]["source"]["path"], "./codex-plugin")
        self.assertEqual(manifest["interface"]["displayName"], "Anima Core")

    def test_mcp_open_workbench_launches_http_for_codex_not_antigravity(self) -> None:
        import os
        import urllib.request
        from anima_core.mcp_server import AnimaMcpServer

        with TemporaryDirectory() as td:
            eng = _make_engine(Path(td))
            old_no_open = os.environ.get("ANIMA_WORKBENCH_NO_OPEN")
            old_port = os.environ.get("ANIMA_WORKBENCH_PORT")
            os.environ["ANIMA_WORKBENCH_NO_OPEN"] = "1"
            os.environ["ANIMA_WORKBENCH_PORT"] = "0"
            try:
                # 1. Codex 客户端 -> 自动启动本地 HTTP 工作台并返回 workbench_url
                codex_srv = AnimaMcpServer(eng)
                try:
                    codex_srv.handle_request(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {"clientInfo": {"name": "Codex Desktop", "version": "26.1215"}},
                        }
                    )
                    resp = codex_srv.handle_request(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {"name": "anima_open_workbench", "arguments": {"tab": "personas"}},
                        }
                    )
                    assert resp is not None
                    sc = resp["result"]["structuredContent"]
                    self.assertIn("workbench_url", sc)
                    self.assertTrue(sc["workbench_url"].endswith("/?tab=personas"))
                    with urllib.request.urlopen(sc["workbench_url"], timeout=3) as r:
                        self.assertEqual(r.status, 200)
                finally:
                    codex_srv.close()

                # 2. Antigravity 客户端 -> 保持原生 MCP App 行为，绝不额外启动 HTTP 工作台
                agy_srv = AnimaMcpServer(eng)
                try:
                    agy_srv.handle_request(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {"clientInfo": {"name": "Antigravity", "version": "1.0"}},
                        }
                    )
                    resp_agy = agy_srv.handle_request(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {"name": "anima_open_workbench", "arguments": {"tab": "overview"}},
                        }
                    )
                    assert resp_agy is not None
                    sc_agy = resp_agy["result"]["structuredContent"]
                    self.assertNotIn("workbench_url", sc_agy)
                finally:
                    agy_srv.close()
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


if __name__ == "__main__":
    unittest.main()
