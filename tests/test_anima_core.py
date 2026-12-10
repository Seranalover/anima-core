"""Anima Core 单元测试与端到端集成测试。"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anima_core.config import AnimaConfig
from anima_core.engine import AnimaEngine
from anima_core.importer import import_dsh_readonly
from anima_core.mcp_server import AnimaMcpServer
from anima_core.retrieval import hybrid_recall
from anima_core.tokenizer import bm25_rank, tokenize


class FakeEmbedder:
    """确定性模拟向量器，用于测试 BM25 + Vector RRF 混合检索。"""

    def __init__(self) -> None:
        self._vectors = {
            "咖啡": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "他平时喜欢喝冰美式，不喜欢加糖": np.array([0.96, 0.28, 0.0], dtype=np.float32),
            "他在学 Unity 和 UE5 做游戏": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        }

    def is_model_cached(self) -> bool:
        return True

    def encode_one(self, text: str, is_query: bool = False) -> np.ndarray | None:
        for key, vec in self._vectors.items():
            if key in text or text in key:
                return vec
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)


class AnimaCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name) / "anima_data"
        self.cfg = AnimaConfig(
            data_dir=self.data_dir,
            embedding_enabled=False,
            auto_download_model=False,
        )
        self.engine = AnimaEngine(self.cfg)

    def tearDown(self) -> None:
        self.engine.close()
        self.tmp.cleanup()

    def test_tokenizer_and_bm25(self) -> None:
        toks = tokenize("我在用 Unity 和 Python 写脚本")
        self.assertIn("unity", toks)
        self.assertIn("python", toks)
        self.assertIn("脚本", toks)

        docs = [
            {"id": 1, "text": "他喜欢在深夜喝冰美式写代码"},
            {"id": 2, "text": "他住在江西省南昌市"},
            {"id": 3, "text": "正在学习 Unity 游戏开发和 Shader"},
        ]
        hits = bm25_rank("Unity 游戏开发", docs, lambda d: d["text"])
        self.assertTrue(hits)
        self.assertEqual(hits[0][0]["id"], 3)

    def test_dual_scope_and_scenario_isolation(self) -> None:
        self.engine.upsert_persona(
            persona_id="alpha-persona",
            display_name="角色甲",
            prompt_text="【身份】角色甲",
            corpus=[{"user": "你好", "assistant": "我是角色甲。"}],
            affect_baseline={"guard": 0.7, "affection": 0.5},
        )
        self.engine.switch_scenario("rp", "alpha-persona")

        self.engine.remember("他住在海滨城市", scope="shared_user", tier="core", importance=0.95)
        self.engine.remember("项目采用 SQLite WAL 模式存储记忆", scope="shared_work", tier="long_term")
        self.engine.remember("约定她只准他叫她的名字", scope="persona", persona_id="alpha-persona")

        # work + none 模式下只查工作/个人，不注入 persona 关系记忆和心境
        work_none = self.engine.switch_scenario("work", "none")
        self.assertEqual(work_none["scenario"], "work")
        turn_work_none = self.engine.build_turn_context("SQLite 存储模式是什么")
        self.assertIn("SQLite WAL 模式", turn_work_none)
        self.assertNotIn("准他叫她的名字", turn_work_none)
        self.assertNotIn("【此刻心境】", turn_work_none)

        # work + 激活人设（同人在上班）：保留人设工作态契约与双方约定，但不注入闲聊情绪和示例
        self.engine.switch_scenario("work", "alpha-persona")
        contract_work = self.engine.build_session_start_context()
        self.assertIn("工作态", contract_work)
        self.assertIn("角色甲", contract_work)
        turn_work_persona = self.engine.build_turn_context("我们的约定和 SQLite 模式")
        self.assertIn("SQLite WAL 模式", turn_work_persona)
        self.assertIn("准他叫她的名字", turn_work_persona)
        self.assertNotIn("【此刻心境】", turn_work_persona)

        # rp 模式下注入无数字的自然语言心境和 persona 记忆
        self.engine.switch_scenario("rp", "alpha-persona")
        turn_rp = self.engine.build_turn_context("你还记得我们的约定吗")
        self.assertIn("准他叫她的名字", turn_rp)
        self.assertIn("【此刻心境】", turn_rp)
        self.assertNotRegex(turn_rp, r"好感=|架子=|\d\.\d{2}")

    def test_memory_supersede_and_dedup(self) -> None:
        r1, st1 = self.engine.remember("他目前在学 Unity2D", scope="shared_work")
        self.assertEqual(st1, "created")

        r1_dup, st_dup = self.engine.remember("他目前在学 Unity2D", scope="shared_work")
        self.assertEqual(st_dup, "duplicate")
        self.assertEqual(r1_dup.id, r1.id)

        r2, st2 = self.engine.remember("他已经转为重点学习 UE5", scope="shared_work", supersede_id=r1.id)
        self.assertEqual(st2, "superseded")
        old_rec = self.engine.storage.get_memory(r1.id)
        self.assertIsNotNone(old_rec)
        assert old_rec is not None
        self.assertTrue(old_rec.archived)
        self.assertEqual(old_rec.superseded_by, r2.id)

    def test_hybrid_recall_semantic_bridge(self) -> None:
        fake_emb = FakeEmbedder()
        rec1 = self.engine.storage.insert_memory(
            text="他平时喜欢喝冰美式，不喜欢加糖",
            scope="shared_user",
            embedding=fake_emb.encode_one("他平时喜欢喝冰美式，不喜欢加糖"),
        )
        rec2 = self.engine.storage.insert_memory(
            text="他在学 Unity 和 UE5 做游戏",
            scope="shared_work",
            embedding=fake_emb.encode_one("他在学 Unity 和 UE5 做游戏"),
        )
        # “咖啡” 与 “冰美式” 无任何字面重叠，依赖向量语义召回
        hits = hybrid_recall(
            query="今天想点杯咖啡",
            candidates=[rec1, rec2],
            embedder=fake_emb,  # type: ignore[arg-type]
            limit=3,
        )
        self.assertTrue(hits)
        self.assertEqual(hits[0].record.id, rec1.id)

    def test_multidim_affect_decay_and_inhibition(self) -> None:
        self.engine.upsert_persona(
            persona_id="alpha",
            display_name="角色甲",
            prompt_text="傲娇",
            affect_baseline={"joy": 0.30, "anger": 0.20, "guard": 0.70, "affection": 0.50},
        )
        t0 = 1_700_000_000.0
        snap1 = self.engine.affect.apply_delta(
            "alpha",
            {"anger": 0.50},
            guard_delta=0.15,
            reason="被戳中痛处",
            now=t0,
        )
        self.assertAlmostEqual(snap1.dims["anger"], 0.70, places=2)

        # 快乐大幅上升应抑制怒气
        snap2 = self.engine.affect.apply_delta(
            "alpha",
            {"joy": 0.40},
            reason="收到认真道歉",
            now=t0 + 60,
        )
        self.assertLess(snap2.dims["anger"], snap1.dims["anger"])

        # 经过 24 小时（4 个 anger 半衰期）应明显向基线 0.20 回落
        snap3 = self.engine.affect.get_state("alpha", now=t0 + 24 * 3600)
        self.assertLess(abs(snap3.dims["anger"] - 0.20), 0.15)

        # 注入文本绝不包含小数，且经过 7 天消化后不再把旧触发挂在嘴边
        line_fresh = snap1.format_prompt_line({"joy": 0.30, "anger": 0.20, "guard": 0.70, "affection": 0.50})
        self.assertNotRegex(line_fresh, r"\d\.\d+")
        self.assertIn("被戳中痛处", line_fresh)

        snap_old = self.engine.affect.get_state("alpha", now=t0 + 7 * 24 * 3600)
        line_old = snap_old.format_prompt_line({"joy": 0.30, "anger": 0.20, "guard": 0.70, "affection": 0.50})
        self.assertNotIn("被戳中痛处", line_old)

    def test_readonly_importer_on_fixture_dsh(self) -> None:
        fake_dsh = Path(self.tmp.name) / "fake_dsh"
        (fake_dsh / "storages").mkdir(parents=True)
        (fake_dsh / "fish-memory").mkdir(parents=True)

        lume_data = {
            "tables": {
                "custom_personas": {
                    "alpha-persona": {
                        "displayName": "角色甲",
                        "description": "傲娇设定",
                        "promptText": "【身份】角色甲",
                        "corpus": [{"user": "你好", "assistant": "有事快说。"}],
                    }
                },
                "style_rules": {
                    "alpha-persona": [
                        {"rule": "用平等能拌嘴的调子", "at": 1796558860285},
                        {"rule": "用户反馈是：上一轮助手回复太长", "at": 1796665138815},
                    ]
                },
                "memory_facts": {
                    "alpha-persona": [
                        {"text": "他在学 Unity 和 UE5 做游戏", "scope": "stable"},
                        {"text": "他住在海滨城市", "scope": "stable"},
                        {"text": "我已准许他直接叫我的名字", "scope": "stable"},
                    ]
                },
            }
        }
        (fake_dsh / "storages" / "lume_persona_identity.json").write_text(
            json.dumps(lume_data, ensure_ascii=False), encoding="utf-8"
        )
        fish_data = {
            "memories": [
                {"text": "写 Python 异步任务时记得加超时", "importance": 0.9, "category": "stable_profile", "tags": ["Python"]},
                {"text": "他答应离开前说一声", "importance": 0.8, "category": "event", "tags": ["约定"]},
            ]
        }
        (fake_dsh / "fish-memory" / "ws_--D-Documents-PythonProject-python-learn--.json").write_text(
            json.dumps(fish_data, ensure_ascii=False), encoding="utf-8"
        )

        report = import_dsh_readonly(self.engine, dsh_home=fake_dsh, compute_embeddings=False)
        self.assertEqual(report["personas_imported"], 1)
        self.assertEqual(report["style_rules_imported"], 1)
        self.assertEqual(report["lume_memories_imported"], 3)
        self.assertEqual(report["fish_memories_imported"], 2)

        work_mems = self.engine.storage.list_memories(scopes=["shared_work"])
        self.assertTrue(any("Unity" in m.text for m in work_mems))
        self.assertTrue(any("Python" in m.text for m in work_mems))

    def test_persona_isolation_and_relational_guard(self) -> None:
        self.engine.upsert_persona(
            persona_id="alpha-persona",
            display_name="角色甲",
            prompt_text="傲娇设定",
        )
        self.engine.upsert_persona(
            persona_id="beta-persona",
            display_name="角色乙",
            prompt_text="元气猫娘",
        )
        self.engine.remember("他住在海滨城市", scope="shared_user")
        self.engine.remember("在学 UE5 渲染管线", scope="shared_work")
        self.engine.remember(
            "他怕我们之间的记录消失，不想让我显得无所谓",
            scope="persona",
            persona_id="alpha-persona",
        )

        # 试图把第一人称关系记忆写进 shared_user 时必须被拦截
        with self.assertRaises(ValueError):
            self.engine.remember("他答应每天都会陪我聊天", scope="shared_user")

        # 切到新角色卡 beta-persona 的 rp 模式：严格只看自己 persona，不看角色甲，也不看 shared_user/shared_work
        self.engine.switch_scenario("rp", "beta-persona")
        rp_ctx = self.engine.build_turn_context("我们之间的记录和 UE5 以及海滨城市")
        self.assertNotIn("我们之间的记录", rp_ctx)
        self.assertNotIn("UE5", rp_ctx)
        self.assertNotIn("海滨城市", rp_ctx)

        # 切到 beta-persona 的 daily 模式：可看纯客观 shared_user，但绝不看角色甲和 shared_work
        self.engine.switch_scenario("daily", "beta-persona")
        daily_ctx = self.engine.build_turn_context("我们之间的记录和 UE5 以及海滨城市")
        self.assertNotIn("我们之间的记录", daily_ctx)
        self.assertNotIn("UE5", daily_ctx)
        self.assertIn("海滨城市", daily_ctx)

    def test_importer_isolates_first_person_relations(self) -> None:
        from anima_core.importer import classify_memory_scope

        scope1, _ = classify_memory_scope("他怕我们之间的记录消失；说他会伤心，不像我显得无所谓。")
        scope2, _ = classify_memory_scope("他答应每次离开前跟我说一声，不突然走掉。")
        scope3, _ = classify_memory_scope("QQ 群聊权限分三档：主人全权、亲友只做轻任务。")
        scope4, _ = classify_memory_scope("他平时给学生上课、做课程 PPT，还自己打理电商。")
        self.assertEqual(scope1, "persona")
        self.assertEqual(scope2, "persona")
        self.assertEqual(scope3, "persona")
        self.assertEqual(scope4, "shared_user")

    def test_mcp_app_resources_and_actions(self) -> None:
        server = AnimaMcpServer(self.engine)
        init = server.handle_request({"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
        assert init is not None
        self.assertIn("resources", init["result"]["capabilities"])

        rlist = server.handle_request({"jsonrpc": "2.0", "id": 11, "method": "resources/list"})
        assert rlist is not None
        uris = [r["uri"] for r in rlist["result"]["resources"]]
        self.assertIn("ui://anima-core/workbench.html", uris)

        rread = server.handle_request({"jsonrpc": "2.0", "id": 12, "method": "resources/read", "params": {"uri": "ui://anima-core/workbench.html"}})
        assert rread is not None
        item = rread["result"]["contents"][0]
        self.assertEqual(item["mimeType"], "text/html;profile=mcp-app")
        self.assertIn("ui/initialize", item["text"])

        open_res = server.handle_request(
            {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "anima_open_workbench", "arguments": {}}}
        )
        assert open_res is not None
        self.assertFalse(open_res["result"]["isError"])
        self.assertIn("structuredContent", open_res["result"])

        act_res = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "name": "anima_app_action",
                    "arguments": {"action": "create_memory", "payload": {"text": "在工作台添加的记录", "scope": "shared_work"}},
                },
            }
        )
        assert act_res is not None
        self.assertFalse(act_res["result"]["isError"])
        mid = act_res["result"]["structuredContent"]["memory"]["id"]

        upd_res = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 15,
                "method": "tools/call",
                "params": {
                    "name": "anima_app_action",
                    "arguments": {"action": "update_memory", "payload": {"id": mid, "text": "工作台编辑后的记录", "tier": "core"}},
                },
            }
        )
        assert upd_res is not None
        self.assertEqual(upd_res["result"]["structuredContent"]["memory"]["tier"], "core")

    def test_http_web_ui_server(self) -> None:
        import threading
        import urllib.request
        from anima_core.web_ui import create_http_server

        self.engine.remember("Web UI 本地 HTTP 服务测试", scope="shared_work")
        server = create_http_server(host="127.0.0.1", port=0, engine=self.engine)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("Anima Core 工作台", html)

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/call",
                data=json.dumps({"action": "recall_test", "payload": {"query": "HTTP 服务"}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body["ok"])
                self.assertTrue(any("HTTP 服务测试" in h["text"] for h in body["data"]["hits"]))
        finally:
            server.shutdown()
            server.server_close()

    def test_workbench_sorting_tags_and_source_filters(self) -> None:
        from anima_core.workbench import build_dashboard

        m1, _ = self.engine.remember("记忆一：低重要度", scope="shared_work", importance=0.3, tags=["Python", "基础"], source="agent")
        m2, _ = self.engine.remember("记忆二：高重要度", scope="shared_work", importance=0.95, tags=["Unity", "渲染"], source="workbench")
        self.engine.storage.mark_recalled([m1.id, m1.id])

        # 按重要度排序
        d_imp = build_dashboard(self.engine, {"sort_by": "importance_desc"})
        self.assertEqual(d_imp["memories"][0]["id"], m2.id)

        # 按召回次数排序
        d_rec = build_dashboard(self.engine, {"sort_by": "recall_desc"})
        self.assertEqual(d_rec["memories"][0]["id"], m1.id)

        # 标签聚合与标签过滤
        tag_map = {t["tag"]: t["count"] for t in d_imp["available_tags"]}
        self.assertEqual(tag_map.get("Unity"), 1)
        d_tag = build_dashboard(self.engine, {"tag": "Unity"})
        self.assertEqual([m["id"] for m in d_tag["memories"]], [m2.id])

        # 来源过滤
        d_src = build_dashboard(self.engine, {"source": "agent"})
        self.assertEqual([m["id"] for m in d_src["memories"]], [m1.id])

    def test_diary_isolation_mood_snapshot_and_markdown_sync(self) -> None:
        from anima_core.workbench import handle_workbench_action

        self.engine.upsert_persona(
            persona_id="beta-persona",
            display_name="角色乙",
            prompt_text="元气助手",
            affect_baseline={"joy": 0.65, "affection": 0.60, "guard": 0.35},
        )
        self.engine.upsert_persona(
            persona_id="alpha-persona",
            display_name="角色甲",
            prompt_text="傲娇设定",
        )

        # 1. 角色乙写日记：带情感快照 + 生成专属目录 Markdown
        self.engine.switch_scenario("daily", "beta-persona")
        d_beta, md_beta = self.engine.write_diary(
            "今天把日记系统焊上去了，记忆终于分门别类收好了。",
            title="日记模块上线",
            entry_date="2026-12-10",
            tags=["里程碑"],
        )
        self.assertEqual(d_beta.owner_key, "beta-persona")
        self.assertIn("affection", d_beta.mood_snapshot)
        self.assertIsNotNone(md_beta)
        assert md_beta is not None
        self.assertTrue(Path(md_beta).exists())
        md_text = Path(md_beta).read_text(encoding="utf-8")
        self.assertIn("日记模块上线", md_text)
        self.assertIn("心境快照", md_text)

        # 2. 切到角色甲：读不到角色乙日记，各自严格隔离
        self.engine.switch_scenario("daily", "alpha-persona")
        self.assertEqual(self.engine.read_diary(), [])
        d_alpha, md_alpha = self.engine.write_diary(
            "今天一切正常。",
            entry_date="2026-12-10",
        )
        self.assertEqual(d_alpha.owner_key, "alpha-persona")
        self.assertNotEqual(md_alpha, md_beta)

        # 3. work 模式写工作日志：不带情感快照
        self.engine.switch_scenario("work")
        d_work, md_work = self.engine.write_diary(
            "完成 diaries 表与 Markdown 同步器。",
            title="Devlog",
            entry_date="2026-12-10",
        )
        self.assertEqual(d_work.owner_key, "work")
        self.assertEqual(d_work.mood_snapshot, {})
        self.assertNotIn("心境快照", Path(md_work).read_text(encoding="utf-8"))  # type: ignore[arg-type]

        # 4. 更新与删除同步更新/清理 Markdown 文件 + MCP 工具验证
        server = AnimaMcpServer(self.engine)
        read_res = server.handle_request(
            {"jsonrpc": "2.0", "id": 30, "method": "tools/call", "params": {"name": "anima_query", "arguments": {"mode": "diary", "query": "Devlog"}}}
        )
        assert read_res is not None
        parsed_read = json.loads(read_res["result"]["content"][0]["text"])
        self.assertEqual(len(parsed_read), 1)

        handle_workbench_action(self.engine, "update_diary", {"id": d_beta.id, "content": "修改后的日记正文"})
        self.assertIn("修改后的日记正文", Path(md_beta).read_text(encoding="utf-8"))

        handle_workbench_action(self.engine, "delete_diary", {"id": d_beta.id})
        self.assertFalse(Path(md_beta).exists())

    def test_mcp_server_protocol(self) -> None:
        server = AnimaMcpServer(self.engine)
        init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
        assert init_resp is not None
        self.assertEqual(init_resp["result"]["protocolVersion"], "2025-03-26")

        list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert list_resp is not None
        tool_names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertEqual(
            set(tool_names),
            {
                "anima_query",
                "anima_save",
                "anima_switch_mode",
                "anima_forget",
                "anima_upsert_persona",
                "anima_open_workbench",
                "anima_app_action",
            },
        )

        # 通过新统一入口 anima_save 写入，再通过 anima_query 检索
        call_resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "anima_save",
                    "arguments": {"kind": "memory", "text": "使用 Python 3.11 开发核心插件", "scope": "shared_work"},
                },
            }
        )
        assert call_resp is not None
        self.assertFalse(call_resp["result"]["isError"])
        body = json.loads(call_resp["result"]["content"][0]["text"])
        self.assertEqual(body["status"], "created")

        q_resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "anima_query", "arguments": {"mode": "recall", "query": "Python 3.11"}},
            }
        )
        assert q_resp is not None
        q_body = json.loads(q_resp["result"]["content"][0]["text"])
        self.assertTrue(any("Python 3.11" in h["text"] for h in q_body["hits"]))

    def test_stop_hook_auto_capture(self) -> None:
        self.engine.upsert_persona(persona_id="beta-persona", display_name="角色乙", prompt_text="助手")
        self.engine.switch_scenario("work")
        res_w = self.engine.process_turn_end("以后这里的代码都用 Python 3.11 写。")
        self.assertEqual(len(res_w["captured_memories"]), 1)
        work_mems = self.engine.storage.list_memories(scopes=["shared_work"])
        self.assertTrue(any("Python 3.11" in m.text for m in work_mems))

        self.engine.switch_scenario("daily", "beta-persona")
        res_d = self.engine.process_turn_end("我喜欢深夜写代码的时候听纯音乐。记得我们每周五复盘一次。")
        self.assertEqual(len(res_d["captured_memories"]), 2)
        user_mems = self.engine.storage.list_memories(scopes=["shared_user"])
        per_mems = self.engine.storage.list_memories(scopes=["persona"], persona_id="beta-persona")
        self.assertTrue(any("用户喜欢深夜写代码" in m.text for m in user_mems))
        self.assertTrue(any("每周五复盘" in m.text for m in per_mems))

        # 疑问句绝不能被误抓成记忆
        res_q = self.engine.process_turn_end("要不要现在就把我们的插件发布到GitHub上开源？！能不能找找类似插件？")
        self.assertEqual(res_q["captured_memories"], [])

    def test_starter_persona_presets_only_seed_when_empty(self) -> None:
        from anima_core.presets import seed_default_personas

        seeded = seed_default_personas(self.engine, only_if_empty=True)
        self.assertEqual(set(seeded), {"aria-mentor", "momo-daily", "nox-chronicle"})
        # 已有角色时再次调用必须跳过，不覆盖用户数据
        seeded_again = seed_default_personas(self.engine, only_if_empty=True)
        self.assertEqual(seeded_again, [])

    def test_hooks_cli_execution_and_debounce(self) -> None:
        env = dict(os.environ)
        env["ANIMA_DATA_DIR"] = str(self.data_dir)
        env["ANIMA_EMBEDDING_DISABLED"] = "1"
        env["PYTHONUTF8"] = "1"

        self.engine.remember("项目采用 RRF 混合检索算法", scope="shared_work")
        self.engine.switch_scenario("work")

        # 1. SessionStart
        p_start = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "hooks" / "session_start.py")],
            input="{}",
            text=True,
            capture_output=True,
            encoding="utf-8",
            env=env,
            check=True,
        )
        out_start = json.loads(p_start.stdout)
        self.assertIn("injectSteps", out_start)

        # 2. PreInvocation invocationNum=0 应注入
        pre_in = json.dumps({
            "conversationId": "conv_test_1",
            "invocationNum": 0,
            "lastUserInput": "RRF 检索怎么实现",
            "artifactDirectoryPath": self.tmp.name,
        }, ensure_ascii=False)
        p_pre0 = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "hooks" / "pre_invocation.py")],
            input=pre_in,
            text=True,
            capture_output=True,
            encoding="utf-8",
            env=env,
            check=True,
        )
        out_pre0 = json.loads(p_pre0.stdout)
        injected_text = out_pre0["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("RRF 混合检索算法", injected_text)

        # 3. PreInvocation invocationNum=1 应防抖输出 {}
        pre_in_1 = json.dumps({
            "conversationId": "conv_test_1",
            "invocationNum": 1,
            "lastUserInput": "RRF 检索怎么实现",
            "artifactDirectoryPath": self.tmp.name,
        }, ensure_ascii=False)
        p_pre1 = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "hooks" / "pre_invocation.py")],
            input=pre_in_1,
            text=True,
            capture_output=True,
            encoding="utf-8",
            env=env,
            check=True,
        )
        self.assertEqual(json.loads(p_pre1.stdout), {})

        # 4. Stop hook
        p_stop = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "hooks" / "stop.py")],
            input=json.dumps({"terminationReason": "NO_TOOL_CALL", "continuationActive": False, "lastUserInput": "谢谢你"}),
            text=True,
            capture_output=True,
            encoding="utf-8",
            env=env,
            check=True,
        )
        self.assertEqual(json.loads(p_stop.stdout), {})


if __name__ == "__main__":
    unittest.main()
