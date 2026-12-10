"""预下载并验证本地轻量 ONNX Embedding 模型（Xenova/bge-small-zh-v1.5）。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anima_core.config import AnimaConfig
from anima_core.embeddings import LocalOnnxEmbedder


def main() -> int:
    cfg = AnimaConfig.load()
    cfg.ensure_dirs()
    embedder = LocalOnnxEmbedder(cfg)
    print(f"Target model dir: {cfg.model_dir}")
    print(f"Downloading/verifying {cfg.embedding_repo} ({cfg.embedding_file})...")
    ok = embedder.ensure_model_files(allow_download=True)
    if not ok:
        print("ERROR: Failed to download model files.", file=sys.stderr)
        return 1
    vec = embedder.encode_one("测试中文语义向量是否正常工作", is_query=True)
    if vec is None or vec.size == 0:
        print("ERROR: ONNX inference failed.", file=sys.stderr)
        return 1
    print(f"OK! Model ready. Embedding dim={vec.size}, dtype={vec.dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
