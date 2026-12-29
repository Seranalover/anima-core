"""零外部依赖 Stdio MCP Server（JSON-RPC 2.0）。"""

from __future__ import annotations

import json
import os
import sys
import threading
import webbrowser
from typing import Any

from . import __version__
from .diary import format_mood_summary
from .engine import AnimaEngine
from .web_ui import create_http_server, get_workbench_html
from .workbench import handle_workbench_action

WORKBENCH_URI = "ui://anima-core/workbench.html"

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "anima_query",
        "description": "统一只读查询入口：支持检索记忆(recall)、翻阅日记(diary)、查看系统状态(status)、列出人设(personas)、筛查聚类与冲突候选(candidates)或追溯演化链(lineage)。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["recall", "detail", "diary", "status", "personas", "candidates", "lineage", "dream_context"],
                    "default": "recall",
                },
                "query": {"type": "string", "description": "recall 或 diary 模式下的查询关键词/意图"},
                "detail": {
                    "type": "string",
                    "enum": ["full", "index"],
                    "default": "full",
                    "description": "recall 模式下可选 index 返回轻量索引(ID+摘要+时间+可信度)，再用 mode=detail 按 ID 展开",
                },
                "memory_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "detail 模式下要展开完整正文与证据的记忆 ID 列表",
                },
                "memory_id": {"type": "string", "description": "lineage 模式下要追溯演化历史的目标记忆 ID"},
                "scope": {
                    "type": "string",
                    "enum": ["all", "shared_user", "shared_work", "persona"],
                    "default": "all",
                },
                "channel": {
                    "type": "string",
                    "enum": ["all", "default", "work_protocol", "private_relation"],
                    "default": "all",
                    "description": "可选：按通道过滤记忆；work 模式下系统仍强制只放行 work_protocol",
                },
                "conversation_id": {
                    "type": "string",
                    "description": "可选：当前会话 ID（多窗口并发时建议从注入头 [会话=...] 传入以精准隔离）",
                },
                "date_from": {"type": "string", "description": "diary 模式可选起始日期 YYYY-MM-DD"},
                "date_to": {"type": "string", "description": "diary 模式可选结束日期 YYYY-MM-DD"},
                "owner_key": {"type": "string", "description": "可选：diary 模式归属主体；留空自动绑定当前人设或 work。daily 模式下额外支持显式传入 \"work\" 读取工作日志（禁止跨角色读取其他人设）"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 6},
            },
        },
    },
    {
        "name": "anima_save",
        "description": "统一非破坏性写入入口：保存记忆(memory)、写日记(diary)、写跨窗口交接单(handoff)、添加风格规则(style)或微调多维情绪(affect)。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["memory", "diary", "handoff", "style", "affect", "dream", "dream_decision"],
                    "default": "memory",
                },
                "text": {
                    "type": "string",
                    "description": "memory 文本（建议蒸馏成简洁叙事：shared_* 用第三人称他/用户，persona 用角色第一人称我+对方称呼，原话放 evidence）、diary 正文或 style 规则内容",
                },
                "scope": {
                    "type": "string",
                    "enum": ["shared_user", "shared_work", "persona"],
                    "default": "shared_user",
                    "description": "仅 memory 有效：shared_user(纯客观用户背景)、shared_work(工作学习)、persona(当前角色专属关系与约定)",
                },
                "channel": {
                    "type": "string",
                    "enum": ["default", "work_protocol", "private_relation"],
                    "description": "记忆/风格通道：work_protocol(仅 work 模式放行的工作协议与技术事实)、private_relation(日常/陪伴/关系私密内容，work 模式硬屏蔽)、default(通用客观背景)",
                },
                "conversation_id": {
                    "type": "string",
                    "description": "可选：当前会话 ID（多窗口并发时从注入头 [会话=...] 传入）",
                },
                "tier": {
                    "type": "string",
                    "enum": ["core", "long_term", "episodic", "temporary"],
                    "default": "long_term",
                },
                "tags": {"type": "array", "items": {"type": "string"}},
                "importance": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.7},
                "epistemic_type": {
                    "type": "string",
                    "enum": ["stated", "agreement", "inference", "belief", "unknown"],
                    "description": "认知性质：stated(用户明确陈述)、agreement(双方约定)、inference(Agent 推测·禁止直接入 core)、belief(由多条经历归纳的长期认知)、unknown(来源不明)",
                },
                "confidence": {"type": "number", "minimum": 0, "maximum": 1, "description": "内部置信度 0~1"},
                "evidence": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "证据引用列表：若记忆源自本轮对话原话，请传入 [{type:'turn', quote:'原话'}]；必须逐字照抄、不转述，找不到原话就不填、不编造",
                },
                "derived_from": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "写 belief 长期认知时所依据的原始经历 memory_id 列表",
                },
                "supersede_id": {"type": "string", "description": "memory 覆旧归档 ID"},
                "ttl_days": {"type": "number"},
                "ttl_hours": {"type": "number", "description": "handoff 有效期小时数（默认 48 小时）"},
                "next_steps": {"type": "string", "description": "kind=handoff 时可选：下个窗口第一步要做什么"},
                "title": {"type": "string", "description": "diary 短标题"},
                "entry_date": {"type": "string", "description": "diary 日期 YYYY-MM-DD"},
                "mood_note": {
                    "type": "string",
                    "description": "kind=diary 时可选：用角色口吻写一句此刻真实心情；留空时仅在情绪明显波动时生成心境快照",
                },
                "owner_key": {"type": "string", "description": "可选：diary 归属主体；留空自动绑定当前人设或 work。daily 模式下额外支持显式传入 \"work\" 写入工作日志（禁止跨角色写入其他人设）"},
                "persona_id": {"type": "string", "description": "style/memory/affect 可选目标人设 ID"},
                "deltas": {
                    "type": "object",
                    "description": "affect 情绪增量 (joy, trust, anticipation, surprise, sadness, fear, anger, disgust)",
                    "additionalProperties": {"type": "number"},
                },
                "affection_delta": {"type": "number", "default": 0},
                "guard_delta": {"type": "number", "default": 0},
                "reason": {"type": "string", "description": "affect 触发原因、handoff 换窗口原因或 dream_decision 备注"},
                "dream_plan": {
                    "type": "object",
                    "description": "kind=dream 时宿主模型提交的结构化整理方案(beliefs/proposals/thoughts/reflection_diary)",
                },
                "proposal_id": {"type": "string", "description": "kind=dream_decision 时的待审提案 ID (dp_...)"},
                "decision": {
                    "type": "string",
                    "enum": ["approve", "reject"],
                    "description": "kind=dream_decision 时的用户拍板结果",
                },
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
                "conversation_id": {
                    "type": "string",
                    "description": "可选：当前会话 ID；传入时仅切换该会话，多窗口并发时必须传入",
                },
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
                "conversation_id": {
                    "type": "string",
                    "description": "可选：当前会话 ID（多窗口并发时从注入头 [会话=...] 传入）",
                },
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
                "user_callname": {
                    "type": "string",
                    "description": "可选：角色平时对用户的称呼（如 大木头 / 主人），用于归属前缀及提示词称呼约定",
                },
                "user_pronoun": {
                    "type": "string",
                    "description": "可选：记忆中第三人称指代对方的代词（如 他 / 她 / ta），默认 他",
                },
                "self_pronoun": {
                    "type": "string",
                    "description": "可选：角色自称（如 我 / 本小姐），默认 我",
                },
                "core_invariants": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "可选：只读内核原则（骨相），切换场景时置顶保护；留空表示不锁定内核",
                },
                "rp_keep_core": {
                    "type": "boolean",
                    "description": "可选：rp 模式下是否保留双层戏中戏内核（true=保留骨相，false=纯沉浸扮演），默认 true",
                },
                "recency_anchor_enabled": {
                    "type": "boolean",
                    "description": "可选：是否在每轮末尾附带紧凑防稀释内核锚点，默认 true",
                },
                "write_guard_enabled": {
                    "type": "boolean",
                    "description": "可选：是否开启内核冲突写入守卫（拦截自相矛盾的风格/记忆规则），默认 true",
                },
                "sync_memories": {
                    "type": "boolean",
                    "default": False,
                    "description": "修改称呼时是否顺手同步该角色已有自动捕获记忆的说话人前缀",
                },
                "activate": {"type": "boolean", "default": False},
                "scenario": {"type": "string", "enum": ["daily", "rp"], "default": "rp"},
                "conversation_id": {
                    "type": "string",
                    "description": "可选：activate=true 时仅激活到指定会话",
                },
            },
            "required": ["persona_id", "display_name", "prompt_text"],
        },
    },
    {
        "name": "anima_open_workbench",
        "title": "Anima Core",
        "description": "Open the Anima Core visual Workbench (打开 Anima Core 工作台) to inspect and edit memories, diaries, personas, affect, and distillation settings. Launches the local browser Workbench automatically on non-embedded hosts like Codex and Claude Code.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tab": {
                    "type": "string",
                    "enum": ["overview", "memories", "diaries", "personas", "affect"],
                    "description": "Optional initial Workbench tab to open.",
                },
                "open_browser": {
                    "type": "boolean",
                    "description": "Optional: whether to auto-open the local HTTP Workbench in the default browser on hosts without embedded MCP App panes (e.g., Codex, Claude Code).",
                },
            },
        },
        "_meta": {
            "ui": {"resourceUri": WORKBENCH_URI},
            "openai/ui": {
                "entrypoints": [{"type": "global"}, {"type": "thread"}],
            },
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
        self._workbench_server: Any = None
        self._workbench_url: str | None = None
        self._client_name: str = ""
        self._client_supports_mcp_apps: bool = False

    def close(self) -> None:
        if self._workbench_server is not None:
            try:
                self._workbench_server.shutdown()
                self._workbench_server.server_close()
            except Exception:
                pass
            self._workbench_server = None
            self._workbench_url = None

    def _ensure_workbench_http_server(self) -> str | None:
        if self._workbench_url:
            return self._workbench_url
        try:
            preferred = int(os.environ.get("ANIMA_WORKBENCH_PORT", "8767") or "8767")
        except ValueError:
            preferred = 8767
        srv = None
        try:
            srv = create_http_server(port=preferred, engine=self.engine)
        except OSError:
            if preferred != 0:
                try:
                    srv = create_http_server(port=0, engine=self.engine)
                except OSError:
                    return None
            else:
                return None
        actual_port = srv.server_address[1]
        self._workbench_server = srv
        self._workbench_url = f"http://127.0.0.1:{actual_port}"
        threading.Thread(
            target=srv.serve_forever,
            name="anima-mcp-workbench-http",
            daemon=True,
        ).start()
        return self._workbench_url

    def _should_launch_browser_workbench(self, explicit_open: Any) -> bool:
        if explicit_open is True:
            return True
        if explicit_open is False:
            return False
        env_flag = os.environ.get("ANIMA_WORKBENCH_BROWSER", "").strip().lower()
        if env_flag in ("1", "true", "yes", "on"):
            return not self._client_supports_mcp_apps
        if env_flag in ("0", "false", "no", "off"):
            return False
        low_client = self._client_name.lower()
        return ("codex" in low_client or "claude" in low_client) and not self._client_supports_mcp_apps

    def _resolve_session_target(
        self, explicit_conversation_id: str | None
    ) -> tuple[str | None, dict[str, Any] | None]:
        """
        解析 MCP 工具调用的目标会话：
        1. 若调用方显式传入 conversation_id：
           - 若已在 session_states 中存在（或系统尚无任何已注册会话），精确命中该会话且无警告；
           - 若系统中已有其他已注册会话而该 ID 不存在，返回 UNKNOWN_CONVERSATION_ID 阻断警告（防模型幻觉编造或错拼）；
        2. 若未传入且当前仅 <=1 个活跃会话（单窗口常规用法），0 个走全局模板，1 个自动路由到该唯一活跃会话；
        3. 若同时存在 >=2 个并发活跃会话且未传入 conversation_id，不猜测目标会话，返回显式并发冲突警告。
        """
        cid = (explicit_conversation_id or "").strip() or None
        if cid is not None:
            sess = self.engine.storage.get_session_state(cid)
            if sess is not None:
                return cid, None
            known = self.engine.storage.list_session_states(limit=20)
            if not known:
                return cid, None
            return None, {
                "code": "UNKNOWN_CONVERSATION_ID",
                "message": (
                    f"未找到会话 '{cid}' 的注册记录（可能输入有误或为模型自行编造的会话 ID）。"
                    "请从本轮注入头 [会话=...] 核对真实 conversation_id。"
                ),
                "requested_conversation_id": cid,
                "active_conversations": [
                    {
                        "conversation_id": s.conversation_id,
                        "scenario": s.scenario,
                        "active_persona": s.active_persona,
                        "last_seen_at": s.last_seen_at,
                    }
                    for s in known[:10]
                ],
            }

        active = self.engine.storage.list_active_sessions(within_seconds=1800.0)
        if not active:
            return None, None
        if len(active) == 1:
            return active[0].conversation_id, None

        ids_preview = ", ".join(s.conversation_id for s in active)
        warning: dict[str, Any] = {
            "code": "CONCURRENT_SESSIONS_AMBIGUOUS",
            "message": (
                f"检测到 {len(active)} 个并发活跃会话 ({ids_preview})，"
                "且 Antigravity MCP Stdio tools/call 协议不携带宿主 conversationId。"
                "为防止跨会话串台，请从本轮注入头 [会话=...] 获取当前 conversation_id 后显式传入。"
            ),
            "active_conversations": [
                {
                    "conversation_id": s.conversation_id,
                    "scenario": s.scenario,
                    "active_persona": s.active_persona,
                    "last_seen_at": s.last_seen_at,
                }
                for s in active
            ],
        }
        return None, warning

    def handle_request(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notification（无 id）不回包
        if req_id is None:
            return None

        if method == "initialize":
            proto = params.get("protocolVersion") or "2024-11-05"
            client_info = params.get("clientInfo") or {}
            if isinstance(client_info, dict):
                self._client_name = str(client_info.get("name") or "")
            caps = params.get("capabilities") or {}
            caps_str = json.dumps(caps, ensure_ascii=False).lower() if isinstance(caps, dict) else ""
            self._client_supports_mcp_apps = (
                "antigravity" in self._client_name.lower()
                or "modelcontextprotocol/ui" in caps_str
                or "openai/ui" in caps_str
                or "com.google.antigravity/ui" in caps_str
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": "anima-core", "version": __version__},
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

    def _dispatch_tool(
        self, name: str, args: dict[str, Any], *, allow_internal: bool = False
    ) -> tuple[str, dict[str, Any] | None]:
        if name == "anima_query":
            mode = args.get("mode", "recall")
            if mode == "status":
                return self._dispatch_tool("anima_status", args, allow_internal=True)
            if mode == "personas":
                return self._dispatch_tool("anima_list_personas", args, allow_internal=True)
            if mode == "diary":
                return self._dispatch_tool("anima_read_diary", args, allow_internal=True)
            if mode == "candidates":
                resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
                if warning is not None:
                    return json.dumps(
                        {
                            "blocked": True,
                            "error": warning["code"].lower(),
                            "concurrency_warning": warning,
                            "episodic_clusters": [],
                            "conflict_pairs": [],
                        },
                        ensure_ascii=False,
                        indent=2,
                    ), None
                scope_arg = args.get("scope", "all")
                sc_filter = None if scope_arg == "all" else scope_arg
                channel_arg = args.get("channel", "all")
                channels = None if not channel_arg or channel_arg == "all" else [channel_arg]
                res = self.engine.find_consolidation_candidates(
                    scope=sc_filter,
                    persona_id=args.get("persona_id") or None,
                    channels=channels,
                    conversation_id=resolved_cid,
                    enforce_isolation=True,
                    min_cluster_size=int(args.get("min_cluster_size", 3)),
                )
                return json.dumps(res, ensure_ascii=False, indent=2), None
            if mode == "lineage":
                resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
                if warning is not None:
                    return json.dumps(
                        {
                            "blocked": True,
                            "error": warning["code"].lower(),
                            "concurrency_warning": warning,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ), None
                mid = str(args.get("memory_id") or "").strip()
                if not mid:
                    raise ValueError("lineage mode requires 'memory_id'")
                res = self.engine.get_memory_lineage(
                    mid, conversation_id=resolved_cid, enforce_isolation=True
                )
                return json.dumps(res, ensure_ascii=False, indent=2), None
            if mode == "detail":
                resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
                if warning is not None:
                    return json.dumps(
                        {
                            "blocked": True,
                            "error": warning["code"].lower(),
                            "concurrency_warning": warning,
                            "items": [],
                        },
                        ensure_ascii=False,
                        indent=2,
                    ), None
                mids = args.get("memory_ids") or ([args["memory_id"]] if args.get("memory_id") else [])
                if not mids:
                    raise ValueError("detail mode requires 'memory_ids'")
                res = self.engine.get_memory_details(
                    [str(x) for x in mids],
                    conversation_id=resolved_cid,
                    enforce_isolation=True,
                )
                return json.dumps(res, ensure_ascii=False, indent=2), None
            if mode == "dream_context":
                resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
                if warning is not None:
                    return json.dumps(
                        {
                            "blocked": True,
                            "error": warning["code"].lower(),
                            "concurrency_warning": warning,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ), None
                res = self.engine.get_dream_context(conversation_id=resolved_cid, include_details=True)
                return json.dumps(res, ensure_ascii=False, indent=2), None
            return self._dispatch_tool("anima_recall", {"query": args.get("query", ""), **args}, allow_internal=True)

        if name == "anima_save":
            kind = args.get("kind", "memory")
            if kind == "dream":
                resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
                if warning is not None and warning.get("code") == "UNKNOWN_CONVERSATION_ID":
                    return json.dumps(
                        {
                            "status": "blocked",
                            "error": warning["code"].lower(),
                            "concurrency_warning": warning,
                        },
                        ensure_ascii=False,
                    ), None
                plan_payload = args.get("dream_plan") or args.get("text") or {}
                res = self.engine.apply_dream_plan(
                    plan_payload,
                    conversation_id=resolved_cid if warning is None else None,
                    source_label="dream_host",
                    trigger_reason=str(args.get("reason") or "host_session"),
                )
                return json.dumps(res, ensure_ascii=False, indent=2), None
            if kind == "dream_decision":
                resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
                if warning is not None and warning.get("code") == "UNKNOWN_CONVERSATION_ID":
                    return json.dumps(
                        {
                            "status": "blocked",
                            "error": warning["code"].lower(),
                            "concurrency_warning": warning,
                        },
                        ensure_ascii=False,
                    ), None
                prop_id = str(args.get("proposal_id") or "").strip()
                dec = str(args.get("decision") or "").strip().lower()
                if not prop_id or dec not in ("approve", "reject"):
                    raise ValueError("dream_decision requires 'proposal_id' and decision ('approve'|'reject')")
                res = self.engine.resolve_dream_proposal(
                    prop_id,
                    dec,
                    note=str(args.get("reason") or args.get("text") or ""),
                    conversation_id=resolved_cid if warning is None else None,
                )
                return json.dumps(res, ensure_ascii=False, indent=2), None
            if kind == "handoff":
                resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
                if warning is not None:
                    return json.dumps(
                        {
                            "status": "blocked",
                            "error": warning["code"].lower(),
                            "concurrency_warning": warning,
                        },
                        ensure_ascii=False,
                    ), None
                ttl_hours = args.get("ttl_hours")
                if ttl_hours is None and args.get("ttl_days") is not None:
                    ttl_hours = float(args["ttl_days"]) * 24.0
                res = self.engine.save_handoff(
                    str(args.get("text") or ""),
                    reason=str(args.get("reason") or ""),
                    next_steps=str(args.get("next_steps") or ""),
                    conversation_id=resolved_cid,
                    tags=args.get("tags"),
                    ttl_hours=float(ttl_hours) if ttl_hours is not None else None,
                )
                return json.dumps(res, ensure_ascii=False, indent=2), None
            if kind == "diary":
                return self._dispatch_tool(
                    "anima_write_diary",
                    {
                        "content": args.get("text") or args.get("content", ""),
                        "title": args.get("title", ""),
                        "entry_date": args.get("entry_date"),
                        "tags": args.get("tags"),
                        "owner_key": args.get("owner_key"),
                        "mood_note": args.get("mood_note"),
                        "conversation_id": args.get("conversation_id"),
                    },
                    allow_internal=True,
                )
            if kind == "style":
                return self._dispatch_tool(
                    "anima_add_style_rule",
                    {
                        "rule": args.get("text") or args.get("rule", ""),
                        "persona_id": args.get("persona_id"),
                        "channel": args.get("channel"),
                        "conversation_id": args.get("conversation_id"),
                    },
                    allow_internal=True,
                )
            if kind == "affect":
                return self._dispatch_tool(
                    "anima_update_affect",
                    {
                        "deltas": args.get("deltas") or {},
                        "persona_id": args.get("persona_id"),
                        "affection_delta": args.get("affection_delta", 0.0),
                        "guard_delta": args.get("guard_delta", 0.0),
                        "reason": args.get("reason") or args.get("text", ""),
                        "conversation_id": args.get("conversation_id"),
                    },
                    allow_internal=True,
                )
            return self._dispatch_tool("anima_remember", args, allow_internal=True)

        if name == "anima_open_workbench":
            resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
            st = self.engine.status_summary(
                conversation_id=resolved_cid if warning is None else None
            )
            tab = str(args.get("tab") or "overview").strip() or "overview"
            summary: dict[str, Any] = {
                "scenario": st["scenario"],
                "active_persona": st["active_persona"],
                "memory_counts": st["memory_counts"],
                "initial_tab": tab,
            }
            if self._should_launch_browser_workbench(args.get("open_browser")):
                base_url = self._ensure_workbench_http_server()
                if base_url:
                    target_url = f"{base_url}/?tab={tab}"
                    summary["workbench_url"] = target_url
                    opened = False
                    if os.environ.get("ANIMA_WORKBENCH_NO_OPEN", "0") != "1":
                        try:
                            opened = bool(webbrowser.open(target_url))
                        except Exception:
                            opened = False
                    summary["browser_opened"] = opened
            return json.dumps(summary, ensure_ascii=False), summary

        if name == "anima_app_action":
            action = str(args.get("action") or "")
            payload = args.get("payload") or {}
            if action == "delete_persona" and bool(payload.get("hard_delete", False)):
                raise ValueError("Hard-deleting a persona is not permitted via anima_app_action")
            res = handle_workbench_action(self.engine, action, payload)
            return json.dumps(res, ensure_ascii=False), res

        if not allow_internal and name in {
            "anima_remember",
            "anima_recall",
            "anima_write_diary",
            "anima_read_diary",
            "anima_update_affect",
            "anima_add_style_rule",
            "anima_status",
            "anima_list_personas",
        }:
            raise ValueError(f"Legacy/internal tool '{name}' is not directly callable; use anima_query / anima_save")

        if name == "anima_remember":
            resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
            scope = args.get("scope", "shared_user")
            explicit_pid = args.get("persona_id")
            if warning is not None and (
                warning.get("code") == "UNKNOWN_CONVERSATION_ID"
                or (scope == "persona" and not explicit_pid)
            ):
                return json.dumps(
                    {
                        "status": "blocked",
                        "error": warning["code"].lower(),
                        "concurrency_warning": warning,
                    },
                    ensure_ascii=False,
                ), None

            raw_ev = args.get("evidence")
            norm_ev: list[dict[str, Any]] | None = None
            if isinstance(raw_ev, list):
                norm_ev = [
                    e if isinstance(e, dict) else {"type": "note", "quote": str(e)}
                    for e in raw_ev
                ]
            rec, status = self.engine.remember(
                args["text"],
                scope=scope,
                persona_id=explicit_pid,
                tier=args.get("tier", "long_term"),
                channel=args.get("channel"),
                conversation_id=resolved_cid,
                tags=args.get("tags"),
                importance=float(args.get("importance", 0.7)),
                confidence=float(args["confidence"]) if args.get("confidence") is not None else None,
                epistemic_type=args.get("epistemic_type"),
                evidence=norm_ev,
                derived_from=args.get("derived_from"),
                supersede_id=args.get("supersede_id"),
                ttl_days=args.get("ttl_days"),
            )
            payload: dict[str, Any] = {
                "status": status,
                "id": rec.id,
                "scope": rec.scope,
                "tier": rec.tier,
                "channel": rec.channel,
                "epistemic_type": rec.epistemic_type,
                "confidence": round(rec.confidence, 3),
                "evidence": rec.evidence,
                "text": rec.text,
            }
            if warning is not None:
                payload["concurrency_warning"] = warning
            return json.dumps(payload, ensure_ascii=False), None

        if name == "anima_recall":
            resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
            if warning is not None:
                return json.dumps(
                    {
                        "blocked": True,
                        "error": warning["code"].lower(),
                        "concurrency_warning": warning,
                        "core": [],
                        "hits": [],
                    },
                    ensure_ascii=False,
                    indent=2,
                ), None
            scope_arg = args.get("scope", "all")
            scopes = None if scope_arg == "all" else [scope_arg]
            channel_arg = args.get("channel", "all")
            channels = None if not channel_arg or channel_arg == "all" else [channel_arg]
            res = self.engine.recall(
                args["query"],
                scopes=scopes,
                channels=channels,
                conversation_id=resolved_cid,
                limit=int(args.get("limit", 6)),
                mark_recalled=True,
            )
            detail_level = str(args.get("detail") or "full").strip().lower()
            if detail_level == "index":
                payload = {
                    "scenario": res["scenario"],
                    "persona_id": res["persona_id"],
                    "conversation_id": res["conversation_id"],
                    "detail": "index",
                    "core": [
                        {
                            "id": m.id,
                            "scope": m.scope,
                            "epistemic_type": m.epistemic_type,
                            "summary": m.text[:60] + ("..." if len(m.text) > 60 else ""),
                        }
                        for m in res["core"]
                    ],
                    "hits": [
                        {
                            "id": h.record.id,
                            "scope": h.record.scope,
                            "tier": h.record.tier,
                            "epistemic_type": h.record.epistemic_type,
                            "confidence": round(h.record.confidence, 3),
                            "summary": h.record.text[:60] + ("..." if len(h.record.text) > 60 else ""),
                            "score": round(h.score, 4),
                        }
                        for h in res["hits"]
                    ],
                }
                return json.dumps(payload, ensure_ascii=False, indent=2), None
            payload = {
                "scenario": res["scenario"],
                "persona_id": res["persona_id"],
                "conversation_id": res["conversation_id"],
                "channels": res["channels"],
                "embedding_active": res["embedding_active"],
                "core": [
                    {
                        "id": m.id,
                        "scope": m.scope,
                        "channel": m.channel,
                        "epistemic_type": m.epistemic_type,
                        "confidence": round(m.confidence, 3),
                        "text": m.text,
                    }
                    for m in res["core"]
                ],
                "hits": [
                    {
                        "id": h.record.id,
                        "scope": h.record.scope,
                        "tier": h.record.tier,
                        "channel": h.record.channel,
                        "epistemic_type": h.record.epistemic_type,
                        "confidence": round(h.record.confidence, 3),
                        "evidence": h.record.evidence,
                        "text": h.record.text,
                        "score": round(h.score, 4),
                        "bm25_rank": h.bm25_rank,
                        "vector_score": round(h.vector_score, 4) if h.vector_score is not None else None,
                    }
                    for h in res["hits"]
                ],
            }
            if warning is not None:
                payload["concurrency_warning"] = warning
            return json.dumps(payload, ensure_ascii=False, indent=2), None

        if name == "anima_forget":
            resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
            if warning is not None:
                return json.dumps(
                    {
                        "ok": False,
                        "error": warning["code"].lower(),
                        "concurrency_warning": warning,
                    },
                    ensure_ascii=False,
                ), None
            mid = args["memory_id"]
            if args.get("target") == "diary":
                allowed_owner, sc = self.engine.resolve_diary_owner(None, conversation_id=resolved_cid)
                existing_diary = self.engine.storage.get_diary(mid)
                if existing_diary is not None and existing_diary.owner_key != allowed_owner:
                    raise ValueError(
                        f"Diary isolation violation: active session ({sc}/{allowed_owner}) cannot delete diary owned by '{existing_diary.owner_key}'"
                    )
                ok = self.engine.diaries.delete_entry(mid)
                return json.dumps({"ok": ok, "target": "diary", "id": mid}, ensure_ascii=False), None
            sc, locked_pid, allowed_scopes, effective_channels = self.engine.resolve_access_policy(
                conversation_id=resolved_cid,
            )
            existing_mem = self.engine.storage.get_memory(mid)
            if existing_mem is not None and not self.engine.is_memory_accessible(
                existing_mem,
                allowed_scopes=allowed_scopes,
                active_persona_id=locked_pid,
                allowed_channels=effective_channels,
            ):
                raise ValueError(
                    f"Isolation violation: memory '{mid}' is outside current session ({sc}/{locked_pid}) boundary"
                )
            ok = (
                self.engine.storage.delete_memory(mid)
                if args.get("hard_delete")
                else self.engine.storage.archive_memory(mid)
            )
            return json.dumps({"ok": ok, "target": "memory", "memory_id": mid}, ensure_ascii=False), None

        if name == "anima_switch_mode":
            resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
            if warning is not None:
                return json.dumps(
                    {
                        "applied": False,
                        "error": warning["code"].lower(),
                        "concurrency_warning": warning,
                    },
                    ensure_ascii=False,
                ), None
            res = self.engine.switch_scenario(
                args["scenario"],
                args.get("persona_id"),
                conversation_id=resolved_cid,
            )
            return json.dumps(res, ensure_ascii=False), None

        if name == "anima_update_affect":
            resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
            explicit_pid = args.get("persona_id")
            if warning is not None and (
                warning.get("code") == "UNKNOWN_CONVERSATION_ID" or not explicit_pid
            ):
                return json.dumps(
                    {
                        "updated": False,
                        "error": warning["code"].lower(),
                        "concurrency_warning": warning,
                    },
                    ensure_ascii=False,
                ), None
            snap = self.engine.update_affect(
                args.get("deltas") or {},
                persona_id=explicit_pid,
                conversation_id=resolved_cid,
                affection_delta=float(args.get("affection_delta", 0.0)),
                guard_delta=float(args.get("guard_delta", 0.0)),
                reason=args.get("reason", ""),
            )
            res_dict = snap.to_dict()
            if warning is not None:
                res_dict["concurrency_warning"] = warning
            return json.dumps(res_dict, ensure_ascii=False, indent=2), None

        if name == "anima_add_style_rule":
            resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
            explicit_pid = args.get("persona_id")
            explicit_ch = args.get("channel")
            if warning is not None and (
                warning.get("code") == "UNKNOWN_CONVERSATION_ID"
                or not explicit_pid
                or not explicit_ch
            ):
                return json.dumps(
                    {
                        "saved": False,
                        "error": warning["code"].lower(),
                        "concurrency_warning": warning,
                    },
                    ensure_ascii=False,
                ), None
            sc, sess_pid = self.engine.personas.resolve_session_context(
                self.engine.config.default_scenario,
                self.engine.config.default_persona,
                conversation_id=resolved_cid,
            )
            pid = explicit_pid or sess_pid
            channel = explicit_ch or ("work_protocol" if sc == "work" else "default")
            rid, replaced = self.engine.personas.add_style_rule(pid, args["rule"], channel=channel)
            payload = {"id": rid, "persona_id": pid, "channel": channel, "replaced": replaced}
            if warning is not None:
                payload["concurrency_warning"] = warning
            return json.dumps(payload, ensure_ascii=False), None

        if name == "anima_write_diary":
            resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
            if warning is not None:
                return json.dumps(
                    {
                        "saved": False,
                        "error": warning["code"].lower(),
                        "concurrency_warning": warning,
                    },
                    ensure_ascii=False,
                ), None
            allowed_owner, sc = self.engine.resolve_diary_owner(None, conversation_id=resolved_cid)
            req_owner = str(args.get("owner_key") or "").strip()
            target_owner = req_owner or allowed_owner
            allow_work_from_daily = sc == "daily" and target_owner == "work"
            if target_owner != allowed_owner and not allow_work_from_daily:
                raise ValueError(
                    f"Diary isolation violation: active session ({sc}/{allowed_owner}) cannot write owner_key='{req_owner}'"
                )
            rec, md_path = self.engine.write_diary(
                args["content"],
                title=args.get("title", ""),
                entry_date=args.get("entry_date"),
                tags=args.get("tags"),
                owner_key=target_owner,
                mood_note=args.get("mood_note"),
                conversation_id=resolved_cid,
            )
            persona_obj = (
                self.engine.storage.get_persona(rec.owner_key, include_archived=True)
                if rec.owner_key != "work"
                else None
            )
            mood_summary = format_mood_summary(
                rec.mood_snapshot,
                baseline=persona_obj.affect_baseline if persona_obj else None,
                lang="zh",
            )
            payload = {
                "id": rec.id,
                "owner_key": rec.owner_key,
                "entry_date": rec.entry_date,
                "title": rec.title,
                "md_path": md_path,
                "mood_summary": mood_summary,
            }
            return json.dumps(payload, ensure_ascii=False, indent=2), None

        if name == "anima_read_diary":
            resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
            if warning is not None:
                return json.dumps(
                    {
                        "blocked": True,
                        "error": warning["code"].lower(),
                        "concurrency_warning": warning,
                        "entries": [],
                    },
                    ensure_ascii=False,
                    indent=2,
                ), None
            allowed_owner, sc = self.engine.resolve_diary_owner(None, conversation_id=resolved_cid)
            req_owner = str(args.get("owner_key") or "").strip()
            target_owner = req_owner or allowed_owner
            allow_work_from_daily = sc == "daily" and target_owner == "work"
            if target_owner != allowed_owner and not allow_work_from_daily:
                raise ValueError(
                    f"Diary isolation violation: active session ({sc}/{allowed_owner}) cannot read owner_key='{req_owner}'"
                )
            entries = self.engine.read_diary(
                owner_key=target_owner,
                conversation_id=resolved_cid,
                date_from=args.get("date_from"),
                date_to=args.get("date_to"),
                query=args.get("query"),
                limit=int(args.get("limit", 10)),
            )
            persona_obj = (
                self.engine.storage.get_persona(target_owner, include_archived=True)
                if target_owner != "work"
                else None
            )
            baseline = persona_obj.affect_baseline if persona_obj else None
            items = [
                {
                    "id": e.id,
                    "owner_key": e.owner_key,
                    "entry_date": e.entry_date,
                    "title": e.title,
                    "content": e.content,
                    "tags": e.tags,
                    "mood_summary": format_mood_summary(
                        e.mood_snapshot, baseline=baseline, lang="zh"
                    ),
                }
                for e in entries
            ]
            return json.dumps(items, ensure_ascii=False, indent=2), None

        if name == "anima_status":
            resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
            if warning is not None and warning.get("code") == "UNKNOWN_CONVERSATION_ID":
                return json.dumps(
                    {
                        "ok": False,
                        "error": warning["code"].lower(),
                        "concurrency_warning": warning,
                    },
                    ensure_ascii=False,
                    indent=2,
                ), None
            summary = self.engine.status_summary(conversation_id=resolved_cid)
            if warning is not None:
                summary["concurrency_warning"] = warning
            return json.dumps(summary, ensure_ascii=False, indent=2), None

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
            old_prof = self.engine.storage.get_persona(args["persona_id"], include_archived=True)
            prof = self.engine.upsert_persona(
                persona_id=args["persona_id"],
                display_name=args["display_name"],
                description=args.get("description", ""),
                prompt_text=args["prompt_text"],
                corpus=args.get("corpus"),
                affect_baseline=args.get("affect_baseline"),
                user_callname=args.get("user_callname", old_prof.user_callname if old_prof else ""),
                user_pronoun=args.get("user_pronoun", old_prof.user_pronoun if old_prof else "他"),
                self_pronoun=args.get("self_pronoun", old_prof.self_pronoun if old_prof else "我"),
                core_invariants=args.get("core_invariants"),
                rp_keep_core=args.get("rp_keep_core"),
                recency_anchor_enabled=args.get("recency_anchor_enabled"),
                write_guard_enabled=args.get("write_guard_enabled"),
                sync_memories=bool(args.get("sync_memories", False)),
            )
            activated = None
            warning = None
            if args.get("activate"):
                resolved_cid, warning = self._resolve_session_target(args.get("conversation_id"))
                if warning is None:
                    activated = self.engine.switch_scenario(
                        args.get("scenario", "rp"),
                        prof.persona_id,
                        conversation_id=resolved_cid,
                    )
            payload: dict[str, Any] = {
                "persona_id": prof.persona_id,
                "display_name": prof.display_name,
                "activated": activated,
            }
            if warning is not None:
                payload["concurrency_warning"] = warning
            return json.dumps(payload, ensure_ascii=False), None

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
        server.close()
        server.engine.close()


if __name__ == "__main__":
    main()
