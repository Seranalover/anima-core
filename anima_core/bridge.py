"""Persistent NDJSON stdio bridge for external host adapters (e.g., DeepSeek Harness / DSH)."""

from __future__ import annotations

import json
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from . import __version__
from .config import AnimaConfig
from .distiller import is_short_confirmation, should_distill_turn, spawn_background_module
from .engine import AnimaEngine
from .importer import import_dsh_readonly


def sync_lume_readonly_if_needed(
    engine: AnimaEngine,
    *,
    dsh_home: Path | None = None,
) -> dict[str, Any] | None:
    """Import missing custom personas from ~/.dsh/storages/lume_persona_identity.json in read-only mode."""
    root = Path(dsh_home) if dsh_home else (Path.home() / ".dsh")
    lume_file = root / "storages" / "lume_persona_identity.json"
    if not lume_file.exists():
        return None
    try:
        data = json.loads(lume_file.read_text(encoding="utf-8"))
    except Exception as exc:
        sys.stderr.write(f"[anima-bridge] failed to read lume_persona_identity.json: {exc}\n")
        return None

    custom_personas = data.get("tables", {}).get("custom_personas", {})
    if not isinstance(custom_personas, dict) or not custom_personas:
        return None

    existing = {p.persona_id for p in engine.storage.list_personas(include_archived=True)}
    missing = [pid for pid in custom_personas.keys() if pid not in existing]
    if not missing:
        return None

    compute_emb = engine.embedder.is_model_cached() and engine.config.embedding_enabled
    return import_dsh_readonly(
        engine,
        dsh_home=root,
        compute_embeddings=compute_emb,
    )


def _spawn_background_distiller(
    *,
    data_dir: Path,
    user_input: str,
    assistant_output: str | None,
    conversation_id: str | None,
) -> None:
    tmp_dir = data_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    payload_file = tmp_dir / f"distill_{uuid.uuid4().hex}.json"
    payload_file.write_text(
        json.dumps(
            {
                "user_input": user_input,
                "assistant_output": assistant_output,
                "conversation_id": conversation_id,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    spawn_background_module(
        "anima_core.distiller",
        ["--payload-file", str(payload_file)],
        cwd=Path.cwd(),
    )


class AnimaBridgeServer:
    """In-process request dispatcher for the persistent stdio bridge."""

    def __init__(
        self,
        engine: AnimaEngine,
        *,
        readonly_lume_sync: bool = False,
        dsh_home: Path | None = None,
        web_url: str | None = None,
    ) -> None:
        self.engine = engine
        self.web_url = web_url
        self.lume_sync_report: dict[str, Any] | None = None
        if readonly_lume_sync:
            self.lume_sync_report = sync_lume_readonly_if_needed(engine, dsh_home=dsh_home)

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        method = str(req.get("method") or "").strip()
        params = req.get("params") if isinstance(req.get("params"), dict) else {}

        try:
            result = self._dispatch(method, params)
            return {"id": req_id, "ok": True, "result": result}
        except Exception as exc:
            return {"id": req_id, "ok": False, "error": str(exc)}

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "ping":
            default_info = self.engine.build_dsh_contract_section(conversation_id=None)
            return {
                "pong": True,
                "version": __version__,
                "default_scenario": self.engine.config.default_scenario,
                "default_persona": self.engine.config.default_persona,
                "default_contract": default_info["contract"],
                "web_url": self.web_url,
                "lume_sync": self.lume_sync_report,
            }

        if method == "get_workbench_url":
            return {"web_url": self.web_url}

        if method == "get_contract":
            conv_id = str(params.get("conversation_id") or "").strip() or None
            return self.engine.build_dsh_contract_section(conversation_id=conv_id)

        if method == "prefetch_turn":
            conv_id = str(params.get("conversation_id") or "").strip() or None
            query = str(params.get("query") or "").strip()
            turn_index = int(params.get("turn_index") or 0)
            contract_info = self.engine.build_dsh_contract_section(conversation_id=conv_id)
            runtime_info = self.engine.build_dsh_runtime_section(
                query,
                turn_index=turn_index,
                session_id=conv_id or "default",
                conversation_id=conv_id,
            )
            return {
                "scenario": runtime_info["scenario"],
                "persona_id": runtime_info["persona_id"],
                "display_name": contract_info["display_name"],
                "contract": contract_info["contract"],
                "runtime": runtime_info["runtime"],
                "cache_key": f"{conv_id or 'default'}|{query}",
            }

        if method == "turn_end":
            conv_id = str(params.get("conversation_id") or "").strip() or None
            user_input = str(params.get("user_input") or "").strip()
            assistant_raw = params.get("assistant_output")
            assistant_out = str(assistant_raw).strip() if assistant_raw else None
            if not user_input:
                return {"processed": False, "reason": "empty_user_input"}

            d_mode = (self.engine.config.distill_mode or "auto").strip().lower()
            is_host_mode = d_mode in ("host", "agent")
            can_async = (
                self.engine.config.auto_capture_memories
                and d_mode != "off"
                and not is_host_mode
            )
            use_async_distill = False
            if can_async:
                if should_distill_turn(user_input):
                    use_async_distill = True
                elif is_short_confirmation(user_input):
                    use_async_distill = should_distill_turn(user_input, assistant_out)

            end_res = self.engine.process_turn_end(
                user_input,
                assistant_output=assistant_out,
                conversation_id=conv_id,
                run_auto_capture=(not use_async_distill and not is_host_mode),
            )
            dream_lock_owner = self.engine.claim_dream_lock_if_ready(conversation_id=conv_id)

            if use_async_distill:
                _spawn_background_distiller(
                    data_dir=self.engine.config.data_dir,
                    user_input=user_input,
                    assistant_output=assistant_out,
                    conversation_id=conv_id,
                )
            if dream_lock_owner:
                spawn_args = ["--lock-owner", dream_lock_owner]
                if conv_id:
                    spawn_args.extend(["--conversation-id", conv_id])
                spawn_background_module("anima_core.dreamer", spawn_args, cwd=Path.cwd())

            return {
                "processed": True,
                "async_distill": use_async_distill,
                "dream_spawned": bool(dream_lock_owner),
                "affect_updated": bool(end_res.get("affect_updated")),
            }

        if method == "dispose_session":
            return {"disposed": True, "conversation_id": params.get("conversation_id")}

        raise ValueError(f"Unknown bridge method: {method}")


def _start_embedded_workbench(engine: AnimaEngine, preferred_port: int) -> tuple[Any, str | None]:
    """Start local embedded Workbench HTTP server on preferred_port, falling back to port 0 if busy."""
    from .web_ui import create_http_server

    try:
        srv = create_http_server(
            host="127.0.0.1",
            port=int(preferred_port),
            engine=engine,
            allow_loopback_frame=True,
        )
    except OSError as exc:
        if int(preferred_port) == 0:
            sys.stderr.write(f"[anima-bridge] workbench HTTP unavailable: {exc}\n")
            sys.stderr.flush()
            return None, None
        sys.stderr.write(
            f"[anima-bridge] preferred workbench port {preferred_port} busy ({exc}); falling back to ephemeral port\n"
        )
        sys.stderr.flush()
        try:
            srv = create_http_server(
                host="127.0.0.1",
                port=0,
                engine=engine,
                allow_loopback_frame=True,
            )
        except OSError as exc2:
            sys.stderr.write(f"[anima-bridge] fallback workbench HTTP unavailable: {exc2}\n")
            sys.stderr.flush()
            return None, None

    actual_port = srv.server_address[1]
    web_url = f"http://127.0.0.1:{actual_port}"
    threading.Thread(
        target=srv.serve_forever,
        name="anima-embedded-web-ui",
        daemon=True,
    ).start()
    sys.stderr.write(f"[anima-bridge] workbench listening at {web_url}/\n")
    sys.stderr.flush()
    return srv, web_url


def run_stdio_bridge(
    *,
    data_dir: Path | None = None,
    readonly_lume_sync: bool = False,
    web_port: int | None = None,
) -> int:
    """Run persistent NDJSON stdio loop until stdin EOF."""
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    if data_dir is not None:
        resolved_dir = Path(data_dir).expanduser().resolve()
        os.environ["ANIMA_DATA_DIR"] = str(resolved_dir)
        cfg = AnimaConfig.load(resolved_dir)
    else:
        cfg = AnimaConfig.load()
    engine = AnimaEngine(cfg)
    http_server = None
    web_url: str | None = None
    if web_port is not None:
        http_server, web_url = _start_embedded_workbench(engine, web_port)

    server = AnimaBridgeServer(
        engine,
        readonly_lume_sync=readonly_lume_sync,
        web_url=web_url,
    )
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    raise ValueError("Request line must be a JSON object")
                resp = server.handle_request(req)
            except Exception as exc:
                resp = {"id": None, "ok": False, "error": f"Invalid JSON request: {exc}"}
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    finally:
        if http_server is not None:
            http_server.shutdown()
            http_server.server_close()
        engine.close()
    return 0
