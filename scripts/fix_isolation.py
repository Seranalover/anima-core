"""清理并修正既有 anima.db 中被误分类进 shared_user/shared_work 的角色专属记忆。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anima_core.engine import AnimaEngine
from anima_core.importer import classify_memory_scope


def fix_existing_database(engine: AnimaEngine, legacy_persona_id: str | None = None) -> dict:
    personas = engine.storage.list_personas()
    target_pid = legacy_persona_id or (personas[0].persona_id if personas else None)
    if not target_pid or engine.storage.get_persona(target_pid) is None:
        return {"moved_to_persona": 0, "reason": "target persona not found"}

    mems = engine.storage.list_memories(scopes=["shared_user", "shared_work"], limit=2000)
    moved: list[dict[str, str]] = []
    for m in mems:
        source_file = m.source.replace("import:fish:", "") if m.source.startswith("import:fish:") else ""
        new_scope, _ = classify_memory_scope(m.text, source_file=source_file, tags=m.tags)
        if new_scope == "persona" and m.scope != "persona":
            engine.storage.update_memory_scope(m.id, "persona", target_pid)
            moved.append({"id": m.id, "from": m.scope, "text": m.text})

    return {
        "moved_to_persona": len(moved),
        "moved_items": moved,
        "counts_after": engine.storage.count_memories(include_archived=False),
    }


def main() -> int:
    engine = AnimaEngine()
    try:
        res = fix_existing_database(engine)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
