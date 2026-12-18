"""Unit tests for the DSH stdio bridge and layered section builders."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from anima_core.bridge import AnimaBridgeServer
from anima_core.config import AnimaConfig
from anima_core.engine import AnimaEngine


class TestDshBridge(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name) / "anima_data"
        self.dsh_home = Path(self._tmp.name) / "dsh_home"
        (self.dsh_home / "storages").mkdir(parents=True, exist_ok=True)
        self.lume_json = self.dsh_home / "storages" / "lume_persona_identity.json"
        self.lume_payload = {
            "tables": {
                "custom_personas": {
                    "demo-persona": {
                        "displayName": "示例角色",
                        "description": "测试用傲娇角色",
                        "promptText": "我是示例角色。",
                        "corpus": [
                            {"user": "你好", "assistant": "哼，找我有什么事？"}
                        ],
                    }
                },
                "style_rules": {
                    "demo-persona": [{"rule": "说话带点傲娇架子，不用助手套话。"}]
                },
                "memory_facts": {
                    "demo-persona": [{"text": "用户和她约定第一轮只读测试，不写回。"}]
                },
            }
        }
        self.lume_json.write_text(json.dumps(self.lume_payload, ensure_ascii=False), encoding="utf-8")

        self.engine = AnimaEngine(AnimaConfig(data_dir=self.data_dir))
        self.engine.switch_scenario("daily", "demo-persona", conversation_id="sess-1")

    def tearDown(self) -> None:
        self.engine.close()
        self._tmp.cleanup()

    def test_readonly_lume_sync_and_layered_sections(self) -> None:
        before_bytes = self.lume_json.read_bytes()
        server = AnimaBridgeServer(self.engine, readonly_lume_sync=True, dsh_home=self.dsh_home)
        after_bytes = self.lume_json.read_bytes()
        self.assertEqual(before_bytes, after_bytes)
        self.assertIsNotNone(server.lume_sync_report)
        self.assertEqual(server.lume_sync_report["personas_imported"], 1)

        ping = server.handle_request({"id": 1, "method": "ping", "params": {}})
        self.assertTrue(ping["ok"])
        self.assertTrue(ping["result"]["pong"])
        self.assertIn("default_contract", ping["result"])

        c1 = server.handle_request({"id": 2, "method": "get_contract", "params": {"conversation_id": "sess-1"}})
        c2 = server.handle_request({"id": 3, "method": "get_contract", "params": {"conversation_id": "sess-1"}})
        self.assertTrue(c1["ok"])
        self.assertEqual(c1["result"]["contract"], c2["result"]["contract"])
        self.assertIn("〔说话人切换〕", c1["result"]["contract"])
        self.assertIn("示例角色", c1["result"]["contract"])

        pf = server.handle_request(
            {
                "id": 4,
                "method": "prefetch_turn",
                "params": {"conversation_id": "sess-1", "query": "第一轮只读测试", "turn_index": 0},
            }
        )
        self.assertTrue(pf["ok"])
        self.assertEqual(pf["result"]["contract"], c1["result"]["contract"])
        self.assertIn("第一轮只读测试", pf["result"]["runtime"])

        te = server.handle_request(
            {
                "id": 5,
                "method": "turn_end",
                "params": {
                    "conversation_id": "sess-1",
                    "user_input": "记住了，我们明天开始测",
                    "assistant_output": "哼，那我就勉强配合你一次。",
                },
            }
        )
        self.assertTrue(te["ok"])
        self.assertTrue(te["result"]["processed"])

    def test_isolated_data_dir_loads_own_config_json(self) -> None:
        iso_dir = Path(self._tmp.name) / "deepseek_data"
        iso_dir.mkdir(parents=True, exist_ok=True)
        (iso_dir / "config.json").write_text(
            json.dumps({"default_scenario": "daily", "default_persona": "demo-persona"}),
            encoding="utf-8",
        )
        cfg = AnimaConfig.load(iso_dir)
        self.assertEqual(cfg.data_dir, iso_dir)
        self.assertEqual(cfg.model_dir, iso_dir / "models" / "Xenova--bge-small-zh-v1.5")
        self.assertEqual(cfg.default_scenario, "daily")
        self.assertEqual(cfg.default_persona, "demo-persona")

    def test_review_fixes_affect_dedup_timestamp_and_dsh_token_reduction(self) -> None:
        # 1. 第 1 条：平静无变化不注入【此刻心境】；quick_sense_turn 带具体触发事件
        self.engine.upsert_persona(
            persona_id="review-p",
            display_name="大小姐",
            prompt_text="傲娇人设。",
            corpus=[{"user": "你好", "assistant": "哼。"}],
        )
        self.engine.switch_scenario("daily", "review-p", conversation_id="rev-sess")
        calm_rt = self.engine.build_dsh_runtime_section("今天天气如何", turn_index=0, conversation_id="rev-sess")
        self.assertNotIn("【此刻心境】", calm_rt["runtime"])

        snap = self.engine.affect.quick_sense_turn(
            "review-p",
            "刚才帮我把桥接延迟 bug 改掉了，谢谢大小姐",
            assistant_output="我已经把同步阻塞改成了内存缓存预取。",
        )
        self.assertIsNotNone(snap)
        self.assertIn("桥接延迟 bug", snap.last_reason)
        active_rt = self.engine.build_dsh_runtime_section("继续看代码", turn_index=1, conversation_id="rev-sess")
        self.assertIn("【此刻心境】", active_rt["runtime"])
        self.assertIn("桥接延迟 bug", active_rt["runtime"])

        # 2 & 3. 第 2/3 条：importer 保留时间戳、跨库去重、非来源未知；召回折叠近重复但不误杀极性冲突
        old_dsh = Path(self._tmp.name) / "old_dsh"
        (old_dsh / "storages").mkdir(parents=True, exist_ok=True)
        (old_dsh / "fish-memory").mkdir(parents=True, exist_ok=True)
        nov_ts_ms = 1762041600000  # 2025-11-02 UTC
        (old_dsh / "storages" / "lume_persona_identity.json").write_text(
            json.dumps(
                {
                    "tables": {
                        "custom_personas": {},
                        "style_rules": {},
                        "memory_facts": {
                            "review-p": [
                                {"text": "用户不喜欢被叫主人", "at": nov_ts_ms},
                                {"text": "核心底线：任何时候准许她拒绝无理要求", "at": nov_ts_ms},
                            ]
                        },
                    }
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (old_dsh / "fish-memory" / "ws_test.json").write_text(
            json.dumps(
                {
                    "memories": [
                        {"text": "不喜欢被叫主人", "importance": 0.8, "createdAt": nov_ts_ms},
                        {"text": "他最近在喝热美式咖啡", "importance": 0.8, "createdAt": nov_ts_ms},
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        from anima_core.importer import import_dsh_readonly

        rep = import_dsh_readonly(self.engine, dsh_home=old_dsh, compute_embeddings=False)
        self.assertGreaterEqual(rep["skipped_duplicates"], 1)

        # 同一会话的 section() 包含 core 长期档案，且 turn_index >= 1 时不再重复挂跨窗口/示例
        self.engine.remember("他以前非常喜欢喝拿铁咖啡", scope="shared_user", epistemic_type="stated")
        self.engine.remember("他后来不再喝拿铁咖啡了", scope="shared_user", epistemic_type="stated")
        self.engine.remember("他平时喜欢喝冰美式咖啡", scope="shared_user", epistemic_type="stated")
        self.engine.remember("平时喜欢喝冰美式咖啡呀", scope="shared_user", epistemic_type="stated", skip_duplicate_check=True)

        sec = self.engine.build_dsh_contract_section(conversation_id="rev-sess")
        self.assertIn("【核心长期档案", sec["contract"])
        self.assertIn("准许她拒绝无理要求", sec["contract"])

        rt_t0 = self.engine.build_dsh_runtime_section("美式咖啡和拿铁", turn_index=0, conversation_id="rev-sess")["runtime"]
        rt_t2 = self.engine.build_dsh_runtime_section("美式咖啡和拿铁", turn_index=2, conversation_id="rev-sess")["runtime"]
        self.assertNotIn("【核心长期档案", rt_t0)
        self.assertNotIn("【参考口吻示例", rt_t2)
        self.assertNotIn("早期记录·来源未知", rt_t0)
        # 日期格式显示出来，不再全部来源未知
        self.assertRegex(rt_t0, r"\d{4}-\d{2}-\d{2}（.*）")
        # 召回折掉同义近重复之一，且保留极性对比的拿铁两条
        self.assertFalse("他平时喜欢喝冰美式咖啡" in rt_t0 and "平时喜欢喝冰美式咖啡呀" in rt_t0)

    def test_embedded_workbench_frame_headers_and_ephemeral_port_fallback(self) -> None:
        import threading
        import urllib.request
        from anima_core.bridge import _start_embedded_workbench
        from anima_core.web_ui import create_http_server

        # 默认独立 Web UI 必须严格保持 SAMEORIGIN
        srv_default = create_http_server(host="127.0.0.1", port=0, engine=self.engine)
        threading.Thread(target=srv_default.serve_forever, daemon=True).start()
        try:
            p_def = srv_default.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{p_def}/", timeout=3) as resp:
                self.assertEqual(resp.headers.get("X-Frame-Options"), "SAMEORIGIN")
                self.assertIsNone(resp.headers.get("Content-Security-Policy"))
        finally:
            srv_default.shutdown()
            srv_default.server_close()

        # 用独占 socket 占用首选端口，验证 _start_embedded_workbench 自动回退到空闲端口并放行 loopback iframe
        import socket

        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            blocker.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        srv_emb = None
        try:
            busy_port = blocker.getsockname()[1]
            srv_emb, web_url = _start_embedded_workbench(self.engine, busy_port)
            self.assertIsNotNone(srv_emb)
            self.assertIsNotNone(web_url)
            assert web_url is not None
            self.assertNotIn(f":{busy_port}", web_url)

            with urllib.request.urlopen(f"{web_url}/?embed=dsh&theme=dark", timeout=3) as resp:
                self.assertIsNone(resp.headers.get("X-Frame-Options"))
                csp = resp.headers.get("Content-Security-Policy") or ""
                self.assertIn("frame-ancestors 'self' http://127.0.0.1:* http://localhost:* dsh-app:", csp)
                self.assertEqual(resp.headers.get("Cross-Origin-Resource-Policy"), "cross-origin")
                body = resp.read().decode("utf-8")
                self.assertIn('params.get("embed")', body)
                self.assertIn("anima-theme", body)
        finally:
            if srv_emb is not None:
                srv_emb.shutdown()
                srv_emb.server_close()
            blocker.close()

    def test_experience_presets_and_thought_closure_guards(self) -> None:
        from anima_core.distiller import build_distill_prompts
        from anima_core.dreamer import DREAM_THOUGHT_TAG, parse_dream_plan
        from anima_core.workbench import handle_workbench_action

        # 1. 预设切换与持久化（不影响 distill_api_key）
        self.engine.config.distill_api_key = "sk-keep-me"
        r_eco = handle_workbench_action(self.engine, "save_experience_config", {"preset": "eco"})
        self.assertTrue(r_eco["ok"])
        self.assertEqual(r_eco["status"]["experience"]["preset"], "eco")
        self.assertEqual(r_eco["status"]["experience"]["recall_limit"], 3)
        self.assertEqual(self.engine.config.distill_api_key, "sk-keep-me")

        r_imm = handle_workbench_action(self.engine, "save_experience_config", {"preset": "immersive"})
        self.assertEqual(r_imm["status"]["experience"]["preset"], "immersive")
        self.assertEqual(r_imm["status"]["experience"]["recall_limit"], 10)
        self.assertEqual(r_imm["status"]["experience"]["example_max_turns"], 6)

        reloaded = AnimaConfig.load(self.data_dir)
        self.assertEqual(reloaded.recall_limit, 10)
        self.assertEqual(reloaded.example_max_turns, 6)

        r_custom = handle_workbench_action(
            self.engine,
            "save_experience_config",
            {"recall_limit": 7, "core_limit": 5, "style_limit": 7, "continuity_max_turns": 3, "continuity_window_hours": 18, "example_max_turns": 4},
        )
        self.assertEqual(r_custom["status"]["experience"]["preset"], "custom")

        # 2. dream_thought TTL 上限收紧至 3 天，且注入包含 mem_id 便于销账
        plan = parse_dream_plan('{"thoughts":[{"scope":"persona","text":"下次确认一下结果","ttl_days":14}]}')
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertLessEqual(plan.thoughts[0].ttl_days, 3.0)

        self.engine.upsert_persona(persona_id="thought-p", display_name="测试", prompt_text="测试")
        self.engine.switch_scenario("daily", "thought-p", conversation_id="th-sess")
        th_rec, _ = self.engine.remember(
            "记得核对一下压测报告",
            scope="persona",
            persona_id="thought-p",
            tier="temporary",
            tags=[DREAM_THOUGHT_TAG],
            epistemic_type="inference",
            ttl_days=2.0,
        )
        ss = self.engine.build_session_start_context(conversation_id="th-sess")
        self.assertIn(th_rec.id, ss)
        self.assertIn("supersede_id", ss)

        # 3. distiller prompt 明确拦截当轮一次性指令
        sys_p, _ = build_distill_prompts(
            user_input="先测一下 LM Studio 的效果",
            assistant_output="好，我来测",
            scenario="daily",
            user_callname="用户",
            existing_memories=[],
        )
        self.assertIn("当轮一次性指令", sys_p)


if __name__ == "__main__":
    unittest.main()
