"""只读导入本机 ~/.dsh 数据到 Anima Core 测试库。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anima_core.engine import AnimaEngine
from anima_core.importer import import_dsh_readonly


def main() -> int:
    engine = AnimaEngine()
    try:
        compute_emb = engine.embedder.is_model_cached() and engine.config.embedding_enabled
        report = import_dsh_readonly(
            engine,
            compute_embeddings=compute_emb,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print("\nCurrent status:")
        print(json.dumps(engine.status_summary(), ensure_ascii=False, indent=2))
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
