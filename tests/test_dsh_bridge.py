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
                    "draconia-malfoy": {
                        "displayName": "德拉科妮娅",
                        "description": "霍格沃茨纯血大小姐",
                        "promptText": "我是德拉科妮娅·马尔福。",
                        "corpus": [
                            {"user": "你好", "assistant": "马尔福家从不欠人人情。"}
                        ],
                    }
                },
                "style_rules": {
                    "draconia-malfoy": [{"rule": "说话带点傲娇架子，不用助手套话。"}]
                },
                "memory_facts": {
                    "draconia-malfoy": [{"text": "用户和她约定第一轮只读测试，不写回。"}]
                },
            }
        }
        self.lume_json.write_text(json.dumps(self.lume_payload, ensure_ascii=False), encoding="utf-8")

        self.engine = AnimaEngine(AnimaConfig(data_dir=self.data_dir))
        self.engine.switch_scenario("daily", "draconia-malfoy", conversation_id="sess-1")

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
        self.assertIn("德拉科妮娅", c1["result"]["contract"])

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
            json.dumps({"default_scenario": "daily", "default_persona": "draconia-malfoy"}),
            encoding="utf-8",
        )
        cfg = AnimaConfig.load(iso_dir)
        self.assertEqual(cfg.data_dir, iso_dir)
        self.assertEqual(cfg.model_dir, iso_dir / "models" / "Xenova--bge-small-zh-v1.5")
        self.assertEqual(cfg.default_scenario, "daily")
        self.assertEqual(cfg.default_persona, "draconia-malfoy")


if __name__ == "__main__":
    unittest.main()
