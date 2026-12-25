"""工作台共享业务接口：同时服务于 Antigravity MCP App 与独立本地 HTTP Web UI。"""

from __future__ import annotations

from datetime import datetime, timedelta
import time
from typing import Any

from .affect import AFFECT_DIMS, DEFAULT_BASELINE, DIM_LABELS_ZH
from .diary import format_mood_summary
from .engine import AnimaEngine
from .storage import DiaryRecord, MemoryRecord, PersonaProfile


def _serialize_memory(rec: MemoryRecord) -> dict[str, Any]:
    return {
        "id": rec.id,
        "scope": rec.scope,
        "persona_id": rec.persona_id,
        "tier": rec.tier,
        "channel": rec.channel,
        "text": rec.text,
        "tags": rec.tags,
        "importance": round(rec.importance, 3),
        "confidence": round(rec.confidence, 3),
        "epistemic_type": rec.epistemic_type,
        "evidence": rec.evidence,
        "emotion_tag": rec.emotion_tag,
        "source": rec.source,
        "created_at": rec.created_at,
        "updated_at": rec.updated_at,
        "recall_count": rec.recall_count,
        "archived": rec.archived,
        "superseded_by": rec.superseded_by,
        "has_embedding": rec.has_embedding if rec.has_embedding is not None else (rec.embedding is not None),
    }


def _serialize_diary(
    rec: DiaryRecord,
    engine: AnimaEngine,
    baselines: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    md_path = engine.diaries.markdown_path(rec.owner_key, rec.entry_date)
    baseline = None
    if rec.owner_key != "work":
        if baselines is not None and rec.owner_key in baselines:
            baseline = baselines[rec.owner_key]
        else:
            p = engine.storage.get_persona(rec.owner_key, include_archived=True)
            baseline = p.affect_baseline if p else None
    return {
        "id": rec.id,
        "owner_key": rec.owner_key,
        "scenario": rec.scenario,
        "entry_date": rec.entry_date,
        "title": rec.title,
        "content": rec.content,
        "mood_snapshot": rec.mood_snapshot,
        "mood_summary": format_mood_summary(rec.mood_snapshot, baseline=baseline, lang="zh"),
        "mood_summary_en": format_mood_summary(rec.mood_snapshot, baseline=baseline, lang="en"),
        "tags": rec.tags,
        "created_at": rec.created_at,
        "updated_at": rec.updated_at,
        "md_path": str(md_path),
    }


def _serialize_revision(rev: Any) -> dict[str, Any]:
    snap = rev.snapshot or {}
    p_data = snap.get("persona") or {}
    return {
        "rev_id": rev.rev_id,
        "persona_id": rev.persona_id,
        "version": rev.version,
        "change_reason": rev.change_reason,
        "source": rev.source,
        "created_at": rev.created_at,
        "display_name": p_data.get("display_name", ""),
        "style_count": len(snap.get("style_rules") or []),
        "core_count": len(snap.get("core_memories") or []),
    }


def _serialize_persona(p: PersonaProfile, engine: AnimaEngine) -> dict[str, Any]:
    snap = engine.affect.get_state(p.persona_id)
    base_dims = {k: round(float(p.affect_baseline.get(k, DEFAULT_BASELINE[k])), 3) for k in AFFECT_DIMS}
    base_dims["affection"] = round(float(p.affect_baseline.get("affection", 0.45)), 3)
    base_dims["guard"] = round(float(p.affect_baseline.get("guard", 0.35)), 3)
    revs = engine.list_persona_revisions(p.persona_id, limit=25)
    return {
        "persona_id": p.persona_id,
        "display_name": p.display_name,
        "description": p.description,
        "prompt_text": p.prompt_text,
        "corpus": p.corpus,
        "affect_baseline": base_dims,
        "user_callname": p.user_callname,
        "user_pronoun": p.user_pronoun,
        "self_pronoun": p.self_pronoun,
        "core_invariants": list(p.core_invariants),
        "rp_keep_core": bool(p.rp_keep_core),
        "recency_anchor_enabled": bool(p.recency_anchor_enabled),
        "write_guard_enabled": bool(p.write_guard_enabled),
        "avatar_path": str(p.avatar_path or ""),
        "reference_image_path": str(p.reference_image_path or ""),
        "reference_images": list(p.reference_images),
        "updated_at": float(p.updated_at or 0.0),
        "affect": snap.to_dict(),
        "archived": p.archived,
        "related_counts": engine.storage.persona_related_counts(p.persona_id),
        "style_rules": engine.storage.list_style_rules(p.persona_id),
        "corpus_pins": engine.storage.list_corpus_pins(p.persona_id, limit=50),
        "revisions": [_serialize_revision(r) for r in revs],
    }


def _parse_positive_int(raw: Any, default: int, *, minimum: int = 1, maximum: int | None = None) -> int:
    if raw is None or raw == "":
        return default
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return default
    if val < minimum:
        val = minimum
    if maximum is not None and val > maximum:
        val = maximum
    return val


def _parse_date_range(date_from_raw: Any, date_to_raw: Any) -> tuple[str, str, float | None, float | None]:
    date_from = str(date_from_raw or "").strip()
    date_to = str(date_to_raw or "").strip()
    start_ts: float | None = None
    end_exclusive_ts: float | None = None
    if date_from:
        try:
            dt_from = datetime.strptime(date_from, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError(f"Invalid date_from format (expected YYYY-MM-DD): {date_from}") from exc
        start_ts = dt_from.timestamp()
    if date_to:
        try:
            dt_to = datetime.strptime(date_to, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError(f"Invalid date_to format (expected YYYY-MM-DD): {date_to}") from exc
        end_exclusive_ts = (dt_to + timedelta(days=1)).timestamp()
    return date_from, date_to, start_ts, end_exclusive_ts


def _paginate_meta(total_matched: int, page: int, page_size: int) -> tuple[int, int, int]:
    total_pages = max(1, (total_matched + page_size - 1) // page_size)
    clamped_page = max(1, min(page, total_pages))
    offset = (clamped_page - 1) * page_size
    return clamped_page, total_pages, offset


def build_dashboard(engine: AnimaEngine, filters: dict[str, Any] | None = None) -> dict[str, Any]:
    f = filters or {}
    scope = f.get("scope", "all")
    persona_filter = f.get("persona_id", "all")
    tier = f.get("tier", "all")
    channel_filter = str(f.get("channel") or "all")
    source_filter = str(f.get("source") or "all")
    tag_filter = str(f.get("tag") or "").strip()
    sort_by = str(f.get("sort_by") or "updated_desc")
    include_archived = bool(f.get("include_archived", False))
    search = str(f.get("search") or "").strip().lower()
    mem_date_from, mem_date_to, mem_ts_from, mem_ts_before = _parse_date_range(
        f.get("mem_date_from"), f.get("mem_date_to")
    )
    mem_time_field = "created_at" if sort_by in ("created_desc", "created_asc") else "updated_at"
    mem_page_size = _parse_positive_int(f.get("mem_page_size"), 20, minimum=1, maximum=200)
    mem_page_req = _parse_positive_int(f.get("mem_page"), 1, minimum=1)

    all_mems = engine.storage.list_memories(
        include_archived=include_archived,
        tier=None if tier == "all" else tier,
        created_from=mem_ts_from if mem_time_field == "created_at" else None,
        created_before=mem_ts_before if mem_time_field == "created_at" else None,
        updated_from=mem_ts_from if mem_time_field == "updated_at" else None,
        updated_before=mem_ts_before if mem_time_field == "updated_at" else None,
        limit=None,
        include_embedding=False,
    )

    tag_counts: dict[str, int] = {}
    pre_tag_mems: list[MemoryRecord] = []
    for m in all_mems:
        if scope != "all" and m.scope != scope:
            continue
        if channel_filter != "all" and m.channel != channel_filter:
            continue
        if persona_filter != "all":
            if persona_filter == "__shared__":
                if m.persona_id is not None:
                    continue
            elif m.persona_id != persona_filter:
                continue
        if source_filter != "all":
            if source_filter == "import:fish":
                if not m.source.startswith("import:fish"):
                    continue
            elif m.source != source_filter:
                continue
        if search:
            hay = f"{m.text} {' '.join(m.tags)} {m.source}".lower()
            if search not in hay:
                continue
        pre_tag_mems.append(m)
        for t in m.tags:
            tag_counts[t] = tag_counts.get(t, 0) + 1

    if tag_filter:
        matched = [m for m in pre_tag_mems if tag_filter in m.tags]
    else:
        matched = pre_tag_mems

    sort_keys = {
        "updated_desc": (lambda m: m.updated_at, True),
        "created_desc": (lambda m: m.created_at, True),
        "created_asc": (lambda m: m.created_at, False),
        "importance_desc": (lambda m: (m.importance, m.updated_at), True),
        "recall_desc": (lambda m: (m.recall_count, m.importance, m.updated_at), True),
    }
    key_fn, rev = sort_keys.get(sort_by, sort_keys["updated_desc"])
    matched.sort(key=key_fn, reverse=rev)

    mem_total_matched = len(matched)
    mem_page, mem_total_pages, mem_offset = _paginate_meta(mem_total_matched, mem_page_req, mem_page_size)
    paged_mems = matched[mem_offset : mem_offset + mem_page_size]

    available_tags = [
        {"tag": t, "count": c}
        for t, c in sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:30]
    ]

    diary_owner = str(f.get("diary_owner") or "all")
    diary_query = str(f.get("diary_query") or "").strip()
    dia_date_from, dia_date_to, _, _ = _parse_date_range(
        f.get("diary_date_from"), f.get("diary_date_to")
    )
    dia_page_size = _parse_positive_int(f.get("diary_page_size"), 10, minimum=1, maximum=100)
    dia_page_req = _parse_positive_int(f.get("diary_page"), 1, minimum=1)
    dia_owner_arg = None if diary_owner == "all" else diary_owner
    dia_query_arg = diary_query or None
    dia_total_matched = engine.storage.count_diaries_filtered(
        owner_key=dia_owner_arg,
        date_from=dia_date_from or None,
        date_to=dia_date_to or None,
        query=dia_query_arg,
    )
    dia_page, dia_total_pages, dia_offset = _paginate_meta(dia_total_matched, dia_page_req, dia_page_size)
    diary_rows = engine.storage.list_diaries(
        owner_key=dia_owner_arg,
        date_from=dia_date_from or None,
        date_to=dia_date_to or None,
        query=dia_query_arg,
        offset=dia_offset,
        limit=dia_page_size,
    )

    all_persona_profiles = engine.storage.list_personas(include_archived=True)
    baselines = {p.persona_id: p.affect_baseline for p in all_persona_profiles}
    personas = [_serialize_persona(p, engine) for p in all_persona_profiles if not p.archived]
    archived_personas = [
        {
            "persona_id": p.persona_id,
            "display_name": p.display_name,
            "updated_at": p.updated_at,
            "related_counts": engine.storage.persona_related_counts(p.persona_id),
        }
        for p in all_persona_profiles
        if p.archived
    ]
    conv_id = str(f.get("conversation_id") or "").strip() or None
    status = engine.status_summary(conversation_id=conv_id)
    effective_persona = status["active_persona"]
    if not conv_id:
        for sess in status.get("active_sessions") or []:
            spid = str(sess.get("active_persona") or "")
            if spid and spid != "none":
                effective_persona = spid
                break
    status["effective_persona"] = effective_persona
    from .updater import check_for_updates

    update_info = check_for_updates(config=engine.config, non_blocking=True)
    return {
        "status": status,
        "update_info": update_info,
        "dim_labels": DIM_LABELS_ZH,
        "personas": personas,
        "archived_personas": archived_personas,
        "memories": [_serialize_memory(m) for m in paged_mems],
        "available_tags": available_tags,
        "total_memories": len(all_mems),
        "memory_pagination": {
            "page": mem_page,
            "page_size": mem_page_size,
            "total_matched": mem_total_matched,
            "total_pages": mem_total_pages,
            "time_field": mem_time_field,
            "date_from": mem_date_from,
            "date_to": mem_date_to,
        },
        "diaries": [_serialize_diary(d, engine, baselines=baselines) for d in diary_rows],
        "total_diaries": dia_total_matched,
        "diary_pagination": {
            "page": dia_page,
            "page_size": dia_page_size,
            "total_matched": dia_total_matched,
            "total_pages": dia_total_pages,
            "date_from": dia_date_from,
            "date_to": dia_date_to,
        },
    }


def handle_workbench_action(engine: AnimaEngine, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    args = payload or {}

    if action == "dashboard":
        return build_dashboard(engine, args)

    if action == "switch_mode":
        cid = args.get("conversation_id")
        res = engine.switch_scenario(args["scenario"], args.get("persona_id"), conversation_id=cid)
        return {"ok": True, "result": res, "status": engine.status_summary(conversation_id=cid)}

    if action == "save_distill_config":
        from .config import save_config_fields

        mode = str(args.get("distill_mode") or "auto").strip().lower()
        if mode not in ("auto", "host", "local", "api", "off"):
            raise ValueError(f"Unsupported distill_mode: {mode}")
        base_url = str(args.get("distill_base_url") or "").strip().rstrip("/")
        model = str(args.get("distill_model") or "").strip()
        api_key_raw = args.get("distill_api_key")
        clear_key = bool(args.get("clear_api_key", False))

        next_key = (
            ""
            if clear_key
            else (
                api_key_raw.strip()
                if isinstance(api_key_raw, str) and api_key_raw.strip()
                else (engine.config.distill_api_key or "").strip()
            )
        )
        if mode == "api" and (not base_url or not model):
            raise ValueError("api 模式必须同时填写 Base URL 和模型名（如 https://api.deepseek.com/v1 与 deepseek-chat）")
        if mode == "auto" and next_key and (not base_url or not model):
            raise ValueError("已配置 API Key 但缺少 Base URL 或模型名：auto 模式下该 Key 不会生效，请补全端点或改用 local/off")

        updates: dict[str, Any] = {
            "distill_mode": mode,
            "distill_base_url": base_url,
            "distill_model": model,
        }
        engine.config.distill_mode = mode
        engine.config.distill_base_url = base_url
        engine.config.distill_model = model
        if clear_key:
            updates["distill_api_key"] = ""
            engine.config.distill_api_key = ""
        elif isinstance(api_key_raw, str) and api_key_raw.strip():
            updates["distill_api_key"] = api_key_raw.strip()
            engine.config.distill_api_key = api_key_raw.strip()

        save_config_fields(engine.config.data_dir, updates)
        return {"ok": True, "status": engine.status_summary()}

    if action == "save_experience_config":
        from .config import EXPERIENCE_PRESETS, save_config_fields

        preset = str(args.get("preset") or "").strip().lower()
        if preset:
            if preset not in EXPERIENCE_PRESETS:
                raise ValueError(f"Unsupported experience preset: {preset}")
            src = EXPERIENCE_PRESETS[preset]
            recall_limit = int(src["recall_limit"])
            core_limit = int(src["core_limit"])
            style_limit = int(src["style_limit"])
            continuity_max_turns = int(src["continuity_max_turns"])
            continuity_window_hours = float(src["continuity_window_hours"])
            example_max_turns = int(src["example_max_turns"])
        else:
            recall_limit = max(1, min(20, int(args.get("recall_limit", engine.config.recall_limit))))
            core_limit = max(1, min(15, int(args.get("core_limit", engine.config.core_limit))))
            style_limit = max(1, min(15, int(args.get("style_limit", engine.config.style_limit))))
            continuity_max_turns = max(0, min(10, int(args.get("continuity_max_turns", engine.config.continuity_max_turns))))
            continuity_window_hours = max(
                0.0, min(72.0, float(args.get("continuity_window_hours", engine.config.continuity_window_hours)))
            )
            example_max_turns = max(0, min(20, int(args.get("example_max_turns", engine.config.example_max_turns))))

        updates = {
            "recall_limit": recall_limit,
            "core_limit": core_limit,
            "style_limit": style_limit,
            "continuity_max_turns": continuity_max_turns,
            "continuity_window_hours": continuity_window_hours,
            "example_max_turns": example_max_turns,
        }
        engine.config.recall_limit = recall_limit
        engine.config.core_limit = core_limit
        engine.config.style_limit = style_limit
        engine.config.continuity_max_turns = continuity_max_turns
        engine.config.continuity_window_hours = continuity_window_hours
        engine.config.example_max_turns = example_max_turns

        save_config_fields(engine.config.data_dir, updates)
        return {"ok": True, "status": engine.status_summary()}

    if action == "recall_test":
        query = str(args.get("query") or "").strip()
        scenario = args.get("scenario") or None
        persona_id = args.get("persona_id") or None
        channels = args.get("channels") or None
        cid = args.get("conversation_id") or None
        limit = int(args.get("limit", 10))
        res = engine.recall(
            query,
            scenario=scenario,
            persona_id=persona_id,
            channels=channels,
            conversation_id=cid,
            limit=limit,
            include_core=True,
            mark_recalled=False,
        )
        return {
            "scenario": res["scenario"],
            "persona_id": res["persona_id"],
            "scopes": res["scopes"],
            "channels": res["channels"],
            "embedding_active": res["embedding_active"],
            "core": [_serialize_memory(m) for m in res["core"]],
            "hits": [
                {
                    **_serialize_memory(h.record),
                    "score": round(h.score, 4),
                    "bm25_rank": h.bm25_rank,
                    "vector_score": round(h.vector_score, 4) if h.vector_score is not None else None,
                }
                for h in res["hits"]
            ],
        }

    if action == "create_memory":
        rec, status = engine.remember(
            args["text"],
            scope=args.get("scope", "shared_user"),
            persona_id=args.get("persona_id"),
            tier=args.get("tier", "long_term"),
            channel=args.get("channel") or None,
            tags=args.get("tags") or [],
            importance=float(args.get("importance", 0.7)),
            confidence=float(args["confidence"]) if args.get("confidence") is not None else None,
            epistemic_type=args.get("epistemic_type") or "stated",
            evidence=args.get("evidence"),
            derived_from=args.get("derived_from"),
            source="workbench",
            allow_relational=bool(args.get("allow_relational", False)),
        )
        return {"ok": True, "status": status, "memory": _serialize_memory(rec)}

    if action == "update_memory":
        mid = args["id"]
        new_text = args.get("text")
        emb = engine.embedder.encode_one(new_text.strip(), is_query=False) if new_text else None
        updated = engine.storage.update_memory_fields(
            mid,
            text=new_text,
            scope=args.get("scope"),
            persona_id=args.get("persona_id"),
            tier=args.get("tier"),
            channel=args.get("channel"),
            importance=args.get("importance"),
            confidence=args.get("confidence"),
            epistemic_type=args.get("epistemic_type"),
            evidence=args.get("evidence"),
            tags=args.get("tags"),
            archived=args.get("archived"),
            embedding=emb,
        )
        if not updated:
            raise ValueError(f"Memory not found: {mid}")
        return {"ok": True, "memory": _serialize_memory(updated)}

    if action == "delete_memory":
        mid = args["id"]
        hard = bool(args.get("hard_delete", False))
        ok = engine.storage.delete_memory(mid) if hard else engine.storage.archive_memory(mid)
        return {"ok": ok, "id": mid}

    if action == "save_persona":
        pid = args["persona_id"]
        old_prof = engine.storage.get_persona(pid, include_archived=True)
        old_callname = old_prof.user_callname if old_prof else ""
        prof = engine.upsert_persona(
            persona_id=pid,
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
            sync_memories=False,
        )
        synced = 0
        if bool(args.get("sync_memories", False)):
            synced = engine.sync_persona_callname_memories(
                pid, prof.user_callname, old_callname=old_callname
            )
        return {"ok": True, "persona": _serialize_persona(prof, engine), "synced_memories": synced}

    if action == "delete_persona":
        pid = args["persona_id"]
        return engine.delete_or_archive_persona(
            pid,
            hard_delete=bool(args.get("hard_delete", False)),
            confirm_persona_id=args.get("confirm_persona_id"),
            purge_style_and_affect=bool(args.get("purge_style_and_affect", False)),
        )

    if action == "restore_persona":
        pid = args["persona_id"]
        return {"ok": engine.restore_persona(pid), "persona_id": pid}

    if action == "rollback_persona":
        prof = engine.rollback_persona(args["persona_id"], args["rev_id"])
        return {"ok": True, "persona": _serialize_persona(prof, engine)}

    if action == "upload_persona_image":
        prof = engine.save_persona_image(
            args["persona_id"],
            str(args.get("kind") or "").strip(),
            data_url=str(args.get("data_url") or ""),
            label=str(args.get("label") or ""),
            image_id=args.get("image_id") or None,
        )
        return {"ok": True, "persona": _serialize_persona(prof, engine)}

    if action == "update_persona_image_label":
        prof = engine.update_persona_image_label(
            args["persona_id"],
            str(args.get("image_id") or "").strip(),
            str(args.get("label") or ""),
        )
        return {"ok": True, "persona": _serialize_persona(prof, engine)}

    if action == "clear_persona_image":
        prof = engine.clear_persona_image(
            args["persona_id"],
            str(args.get("kind") or "").strip(),
            image_id=args.get("image_id") or None,
        )
        return {"ok": True, "persona": _serialize_persona(prof, engine)}

    if action == "get_persona_image":
        resolved = engine.resolve_persona_image_file(
            args["persona_id"],
            str(args.get("kind") or "").strip(),
            image_id=args.get("image_id") or None,
        )
        if resolved is None:
            return {"ok": True, "exists": False, "data_url": ""}
        import base64

        file_path, mime = resolved
        b64 = base64.b64encode(file_path.read_bytes()).decode("ascii")
        return {
            "ok": True,
            "exists": True,
            "mime": mime,
            "data_url": f"data:{mime};base64,{b64}",
        }

    if action == "consolidation_candidates":
        return engine.find_consolidation_candidates(
            scope=args.get("scope") or None,
            persona_id=args.get("persona_id") or None,
            min_cluster_size=int(args.get("min_cluster_size", 3)),
        )

    if action == "promote_to_belief":
        rec = engine.promote_to_belief(
            args["text"],
            args.get("source_memory_ids") or [],
            scope=args.get("scope", "shared_user"),
            persona_id=args.get("persona_id"),
            channel=args.get("channel") or None,
            importance=float(args.get("importance", 0.78)),
            confidence=float(args.get("confidence", 0.82)),
            source="workbench",
        )
        return {"ok": True, "memory": _serialize_memory(rec)}

    if action == "memory_lineage":
        return engine.get_memory_lineage(args["id"])

    if action == "add_style_rule":
        rid, replaced = engine.personas.add_style_rule(
            args["persona_id"], args["rule"], channel=args.get("channel") or "default"
        )
        return {"ok": True, "id": rid, "replaced": replaced}

    if action == "delete_style_rule":
        return {"ok": engine.storage.delete_style_rule(args["id"])}

    if action == "add_corpus_pin":
        pid = engine.storage.add_corpus_pin(
            args["persona_id"], args.get("user", ""), args["assistant"]
        )
        return {"ok": True, "id": pid}

    if action == "delete_corpus_pin":
        return {"ok": engine.storage.delete_corpus_pin(args["id"])}

    if action == "set_affect":
        pid = args["persona_id"]
        dims = {k: max(0.0, min(1.0, float(v))) for k, v in (args.get("dims") or {}).items() if k in AFFECT_DIMS}
        cur = engine.affect.get_state(pid)
        merged_dims = {**cur.dims, **dims}
        affection = max(0.0, min(1.0, float(args.get("affection", cur.affection))))
        guard = max(0.0, min(1.0, float(args.get("guard", cur.guard))))
        reason = str(args.get("reason") or "工作台手动调整").strip()
        engine.storage.save_affect_raw(
            persona_id=pid,
            dims=merged_dims,
            affection=affection,
            guard=guard,
            last_reason=reason,
            updated_at=time.time(),
        )
        return {"ok": True, "affect": engine.affect.get_state(pid).to_dict()}

    if action == "reset_affect":
        pid = args["persona_id"]
        engine.storage.delete_affect_state(pid)
        return {"ok": True, "affect": engine.affect.get_state(pid).to_dict()}

    if action == "backfill_embeddings":
        count = engine.backfill_embeddings()
        return {"ok": True, "backfilled": count}

    if action == "write_diary":
        rec, md_path = engine.write_diary(
            args["content"],
            title=args.get("title", ""),
            entry_date=args.get("entry_date") or None,
            tags=args.get("tags") or [],
            owner_key=args.get("owner_key") or None,
            mood_note=args.get("mood_note") or None,
        )
        return {
            "ok": True,
            "diary": _serialize_diary(rec, engine),
            "md_path": str(md_path) if md_path else None,
        }

    if action == "update_diary":
        rec, md_path = engine.diaries.update_entry(
            args["id"],
            title=args.get("title"),
            content=args.get("content"),
            tags=args.get("tags"),
            entry_date=args.get("entry_date"),
        )
        return {
            "ok": True,
            "diary": _serialize_diary(rec, engine),
            "md_path": str(md_path) if md_path else None,
        }

    if action == "delete_diary":
        ok = engine.diaries.delete_entry(args["id"])
        return {"ok": ok, "id": args["id"]}

    if action == "backup_database":
        label = str(args.get("label") or "workbench").strip() or "workbench"
        return engine.backup_data(label=label, include_diaries=bool(args.get("include_diaries", True)))

    if action == "run_dream_cycle":
        cid = args.get("conversation_id") or None
        res = engine.run_dream_cycle(
            conversation_id=cid,
            force=bool(args.get("force", True)),
        )
        return {"ok": res.get("status") == "completed", "result": res, "status": engine.status_summary(conversation_id=cid)}

    if action == "resolve_dream_proposal":
        cid = args.get("conversation_id") or None
        prop_id = str(args.get("proposal_id") or "").strip()
        decision = str(args.get("decision") or "").strip().lower()
        note = str(args.get("note") or "")
        if not prop_id or decision not in ("approve", "reject"):
            raise ValueError("proposal_id and valid decision ('approve'|'reject') are required")
        res = engine.resolve_dream_proposal(prop_id, decision, note=note, conversation_id=cid)
        return {"ok": True, "result": res, "status": engine.status_summary(conversation_id=cid)}

    if action == "check_updates":
        from .updater import check_for_updates

        info = check_for_updates(
            config=engine.config,
            force=bool(args.get("force", False)),
            non_blocking=bool(args.get("non_blocking", False)),
        )
        return {"ok": True, "update_info": info}

    if action == "save_update_config":
        from .config import save_config_fields
        from .updater import check_for_updates

        enabled = bool(args.get("update_check_enabled", True))
        save_config_fields(engine.config.data_dir, {"update_check_enabled": enabled})
        engine.config.update_check_enabled = enabled
        info = check_for_updates(config=engine.config, non_blocking=True)
        return {"ok": True, "update_check_enabled": enabled, "update_info": info}

    if action == "upgrade_engine":
        from .updater import check_for_updates, perform_upgrade

        target_ver = str(args.get("target_version") or "").strip() or None
        res = perform_upgrade(target_version=target_ver)
        info = check_for_updates(config=engine.config, non_blocking=True)
        return {**res, "update_info": info}

    raise ValueError(f"Unknown workbench action: {action}")
