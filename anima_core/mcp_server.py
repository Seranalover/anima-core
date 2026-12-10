"""零外部依赖 Stdio MCP Server（JSON-RPC 2.0）。"""

from __future__ import annotations

import json
import sys
from typing import Any

from .engine import AnimaEngine
from .web_ui import get_workbench_html
from .workbench import build_dashboard, handle_workbench_action

WORKBENCH_URI = "ui://anima-core/workbench.html"

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "anima_query",
        "description": "统一只读查询入口：支持检索记忆(recall)、翻阅日记(diary)、查看系统状态(status)或列出人设(personas)。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["recall", "diary", "status", "personas"],
                    "default": "recall",
                },
                "query": {"type": "string", "description": "recall 或 diary 模式下的查询关键词/意图"},
                "scope": {
                    "type": "string",
                    "enum": ["all", "shared_user", "shared_work", "persona"],
                    "default": "all",
                },
                "date_from": {"type": "string", "description": "diary 模式可选起始日期 YYYY-MM-DD"},
                "date_to": {"type": "string", "description": "diary 模式可选结束日期 YYYY-MM-DD"},
                "owner_key": {"type": "string", "description": "diary 模式一般留空只读当前角色或 work"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 6},
            },
        },
    },
    {
        "name": "anima_save",
        "description": "统一非破坏性写入入口：保存记忆(memory)、写日记(diary)、添加风格规则(style)或微调多维情绪(affect)。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["memory", "diary", "style", "affect"],
                    "default": "memory",
                },
                "text": {"type": "string", "description": "memory 文本、diary 正文或 style 规则内容"},
                "scope": {
                    "type": "string",
                    "enum": ["shared_user", "shared_work", "persona"],
                    "default": "shared_user",
                    "description": "仅 memory 有效：shared_user(纯客观用户背景)、shared_work(工作学习)、persona(当前角色专属关系与约定)",
                },
                "tier": {
                    "type": "string",
                    "enum": ["core", "long_term", "episodic", "temporary"],
                    "default": "long_term",
                },
                "tags": {"type": "array", "items": {"type": "string"}},
                "importance": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.7},
                "supersede_id": {"type": "string", "description": "memory 覆旧归档 ID"},
                "ttl_days": {"type": "number"},
                "title": {"type": "string", "description": "diary 短标题"},
                "entry_date": {"type": "string", "description": "diary 日期 YYYY-MM-DD"},
                "owner_key": {"type": "string", "description": "diary 归属主体，默认绑定当前人设或 work"},
                "persona_id": {"type": "string", "description": "style 可选目标人设 ID"},
                "deltas": {
                    "type": "object",
                    "description": "affect 情绪增量 (joy, trust, anticipation, surprise, sadness, fear, anger, disgust)",
                    "additionalProperties": {"type": "number"},
                },
                "affection_delta": {"type": "number", "default": 0},
                "guard_delta": {"type": "number", "default": 0},
                "reason": {"type": "string", "description": "affect 触发原因"},
            },
        },
    },
    {
        "name": "anima_switch_mode",
        "description": "切换当前对话场景（work/daily/rp）或切换激活的人设（如 companion-alpha / none）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenario": {"type": "string", "enum": ["work", "daily", "rp"]},
                "persona_id": {"type": "string"},
            },
            "required": ["scenario"],
        },
    },
    {
        "name": "anima_forget",
        "description": "高危操作：归档或永久删除一条记忆或日记。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "description": "记忆 ID 或日记 ID"},
                "target": {"type": "string", "enum": ["memory", "diary"], "default": "memory"},
                "hard_delete": {"type": "boolean", "default": False},
            },
            "required": ["memory_id"],
        },
    },
    {
        "name": "anima_upsert_persona",
        "description": "高权限操作：创建或更新一张独立人设卡（其 persona 记忆与多维情绪完全与其他角色隔离）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "persona_id": {"type": "string", "description": "唯一英文/短横线 ID，如 companion-alpha"},
                "display_name": {"type": "string"},
                "description": {"type": "string"},
                "prompt_text": {"type": "string"},
                "corpus": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "user": {"type": "string"},
                            "assistant": {"type": "string"},
                        },
                    },
                },
                "affect_baseline": {
                    "type": "object",
                    "additionalProperties": {"type": "number"},
                },
                "activate": {"type": "boolean", "default": False},
                "scenario": {"type": "string", "enum": ["daily", "rp"], "default": "rp"},
            },
            "required": ["persona_id", "display_name", "prompt_text"],
        },
    },
    {
        "name": "anima_open_workbench",
        "title": "Anima Core 工作台",
        "description": "打开 Anima Core 可视化管理工作台（支持查看与编辑记忆、日记、人设、多维情绪及混合召回测试）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tab": {
                    "type": "string",
                    "enum": ["overview", "memories", "diaries", "personas", "affect"],
                }
            },
        },
        "_meta": {
            "ui": {"resourceUri": WORKBENCH_URI},
            "com.google.antigravity/ui": {
                "entrypoints": [
                    {"type": "aux_pane", "title": "Anima Core"},
                    {"type": "global", "title": "Anima Core"},
                ]
            },
        },
    },
    {
        "name": "anima_app_action",
        "description": "Internal workbench UI action bridge.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string"},
                "payload": {"type": "object"},
            },
            "required": ["action"],
        },
        "_meta": {
            "ui": {"visibility": ["app"]},
        },
    },
]


class AnimaMcpServer:
    """极简高效的 MCP Stdio 服务。"""

    def __init__(self, engine: AnimaEngine | None = None) -> None:
        self.engine = engine or AnimaEngine()

    def handle_request(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notification（无 id）不回包
        if req_id is None:
            return None

        if method == "initialize":
            proto = params.get("protocolVersion") or "2024-11-05"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": "anima-core", "version": "0.1.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {
                            "uri": WORKBENCH_URI,
                            "name": "Anima Core Workbench",
                            "description": "Anima Core 记忆、人设与多维情感管理工作台",
                            "mimeType": "text/html;profile=mcp-app",
                            "_meta": {"ui": {"prefersBorder": False}},
                        }
                    ]
                },
            }

        if method == "resources/read":
            uri = params.get("uri", "")
            if uri != WORKBENCH_URI:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32002, "message": f"Resource not found: {uri}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [
                        {
                            "uri": WORKBENCH_URI,
                            "mimeType": "text/html;profile=mcp-app",
                            "text": get_workbench_html(),
                            "_meta": {"ui": {"prefersBorder": False}},
                        }
                    ]
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}}

        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                text, structured = self._dispatch_tool(name, args)
                result_obj: dict[str, Any] = {
                    "content": [{"type": "text", "text": text}],
                    "isError": False,
                }
                if structured is not None:
                    result_obj["structuredContent"] = structured
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": result_obj,
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        if name == "anima_query":
            mode = args.get("mode", "recall")
            if mode == "status":
                return self._dispatch_tool("anima_status", args)
            if mode == "personas":
                return self._dispatch_tool("anima_list_personas", args)
            if mode == "diary":
                return self._dispatch_tool("anima_read_diary", args)
            return self._dispatch_tool("anima_recall", {"query": args.get("query", ""), **args})

        if name == "anima_save":
            kind = args.get("kind", "memory")
            if kind == "diary":
                return self._dispatch_tool(
                    "anima_write_diary",
                    {
                        "content": args.get("text") or args.get("content", ""),
                        "title": args.get("title", ""),
                        "entry_date": args.get("entry_date"),
                        "tags": args.get("tags"),
                        "owner_key": args.get("owner_key"),
                    },
                )
            if kind == "style":
                return self._dispatch_tool(
                    "anima_add_style_rule",
                    {
                        "rule": args.get("text") or args.get("rule", ""),
                        "persona_id": args.get("persona_id"),
                    },
                )
            if kind == "affect":
                return self._dispatch_tool(
                    "anima_update_affect",
                    {
                        "deltas": args.get("deltas") or {},
                        "affection_delta": args.get("affection_delta", 0.0),
                        "guard_delta": args.get("guard_delta", 0.0),
                        "reason": args.get("reason") or args.get("text", ""),
                    },
                )
            return self._dispatch_tool("anima_remember", args)

        if name == "anima_open_workbench":
            dash = build_dashboard(self.engine)
            tab = args.get("tab") or "overview"
            summary = {
                "scenario": dash["status"]["scenario"],
                "active_persona": dash["status"]["active_persona"],
                "memory_counts": dash["status"]["memory_counts"],
                "initial_tab": tab,
            }
            return json.dumps(summary, ensure_ascii=False), {**dash, "initial_tab": tab}

        if name == "anima_app_action":
            res = handle_workbench_action(self.engine, args["action"], args.get("payload") or {})
            return json.dumps(res, ensure_ascii=False), res

        if name == "anima_remember":
            rec, status = self.engine.remember(
                args["text"],
                scope=args.get("scope", "shared_user"),
                tier=args.get("tier", "long_term"),
                tags=args.get("tags"),
                importance=float(args.get("importance", 0.7)),
                supersede_id=args.get("supersede_id"),
                ttl_days=args.get("ttl_days"),
            )
            return json.dumps(
                {"status": status, "id": rec.id, "scope": rec.scope, "tier": rec.tier, "text": rec.text},
                ensure_ascii=False,
            ), None

        if name == "anima_recall":
            scope_arg = args.get("scope", "all")
            scopes = None if scope_arg == "all" else [scope_arg]
            res = self.engine.recall(
                args["query"],
                scopes=scopes,
                limit=int(args.get("limit", 6)),
                mark_recalled=True,
            )
            payload = {
                "scenario": res["scenario"],
                "persona_id": res["persona_id"],
                "embedding_active": res["embedding_active"],
                "core": [{"id": m.id, "scope": m.scope, "text": m.text} for m in res["core"]],
                "hits": [
                    {
                        "id": h.record.id,
                        "scope": h.record.scope,
                        "tier": h.record.tier,
                        "text": h.record.text,
                        "score": round(h.score, 4),
                        "bm25_rank": h.bm25_rank,
                        "vector_score": round(h.vector_score, 4) if h.vector_score is not None else None,
                    }
                    for h in res["hits"]
                ],
            }
            return json.dumps(payload, ensure_ascii=False, indent=2), None

        if name == "anima_forget":
            mid = args["memory_id"]
            if args.get("target") == "diary":
                ok = self.engine.diaries.delete_entry(mid)
                return json.dumps({"ok": ok, "target": "diary", "id": mid}, ensure_ascii=False), None
            ok = (
                self.engine.storage.delete_memory(mid)
                if args.get("hard_delete")
                else self.engine.storage.archive_memory(mid)
            )
            return json.dumps({"ok": ok, "target": "memory", "memory_id": mid}, ensure_ascii=False), None

        if name == "anima_switch_mode":
            res = self.engine.switch_scenario(args["scenario"], args.get("persona_id"))
            return json.dumps(res, ensure_ascii=False), None

        if name == "anima_update_affect":
            snap = self.engine.update_affect(
                args.get("deltas") or {},
                affection_delta=float(args.get("affection_delta", 0.0)),
                guard_delta=float(args.get("guard_delta", 0.0)),
                reason=args.get("reason", ""),
            )
            return json.dumps(snap.to_dict(), ensure_ascii=False, indent=2), None

        if name == "anima_add_style_rule":
            pid = args.get("persona_id") or self.engine.personas.get_active_persona_id()
            rid, replaced = self.engine.personas.add_style_rule(pid, args["rule"])
            return json.dumps({"id": rid, "persona_id": pid, "replaced": replaced}, ensure_ascii=False), None

        if name == "anima_write_diary":
            rec, md_path = self.engine.write_diary(
                args["content"],
                title=args.get("title", ""),
                entry_date=args.get("entry_date"),
                tags=args.get("tags"),
                owner_key=args.get("owner_key"),
            )
            return json.dumps(
                {
                    "id": rec.id,
                    "owner_key": rec.owner_key,
                    "entry_date": rec.entry_date,
                    "title": rec.title,
                    "md_path": md_path,
                    "mood_snapshot": rec.mood_snapshot,
                },
                ensure_ascii=False,
                indent=2,
            ), None

        if name == "anima_read_diary":
            entries = self.engine.read_diary(
                owner_key=args.get("owner_key"),
                date_from=args.get("date_from"),
                date_to=args.get("date_to"),
                query=args.get("query"),
                limit=int(args.get("limit", 10)),
            )
            payload = [
                {
                    "id": e.id,
                    "owner_key": e.owner_key,
                    "entry_date": e.entry_date,
                    "title": e.title,
                    "content": e.content,
                    "tags": e.tags,
                    "mood_snapshot": e.mood_snapshot,
                }
                for e in entries
            ]
            return json.dumps(payload, ensure_ascii=False, indent=2), None

        if name == "anima_status":
            return json.dumps(self.engine.status_summary(), ensure_ascii=False, indent=2), None

        if name == "anima_list_personas":
            items = [
                {
                    "persona_id": p.persona_id,
                    "display_name": p.display_name,
                    "description": p.description,
                }
                for p in self.engine.storage.list_personas()
            ]
            return json.dumps(items, ensure_ascii=False, indent=2), None

        if name == "anima_upsert_persona":
            prof = self.engine.upsert_persona(
                persona_id=args["persona_id"],
                display_name=args["display_name"],
                description=args.get("description", ""),
                prompt_text=args["prompt_text"],
                corpus=args.get("corpus"),
                affect_baseline=args.get("affect_baseline"),
            )
            activated = None
            if args.get("activate"):
                activated = self.engine.switch_scenario(
                    args.get("scenario", "rp"), prof.persona_id
                )
            return json.dumps(
                {
                    "persona_id": prof.persona_id,
                    "display_name": prof.display_name,
                    "activated": activated,
                },
                ensure_ascii=False,
            ), None

        raise ValueError(f"Unknown tool: {name}")

    def serve_stdio(self) -> None:
        if hasattr(sys.stdin, "reconfigure"):
            sys.stdin.reconfigure(encoding="utf-8")
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")

        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except Exception as exc:
                sys.stderr.write(f"[anima-mcp] invalid JSON: {exc}\n")
                continue
            resp = self.handle_request(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def main() -> None:
    server = AnimaMcpServer()
    try:
        server.serve_stdio()
    finally:
        server.engine.close()


if __name__ == "__main__":
    main()
