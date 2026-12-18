"""本地轻量 ONNX Embedding 引擎（默认 Xenova/bge-small-zh-v1.5）。"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import AnimaConfig

logger = logging.getLogger(__name__)

_BGE_QUERY_PREFIX_ZH = "为这个句子生成表示以用于检索相关文章："
_BGE_QUERY_PREFIX_EN = "Represent this sentence for searching relevant passages: "


def _resolve_query_prefix(repo_id: str) -> str:
    lower = repo_id.lower()
    if "bge-" in lower and "-zh" in lower:
        return _BGE_QUERY_PREFIX_ZH
    if "bge-" in lower and "-en" in lower:
        return _BGE_QUERY_PREFIX_EN
    return ""


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    norm = np.where(norm == 0, 1.0, norm)
    return (vec / norm).astype(np.float32)


class LocalOnnxEmbedder:
    """基于 onnxruntime + tokenizers 的零重依赖本地句向量引擎。"""

    def __init__(self, config: AnimaConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._session = None
        self._tokenizer = None
        self._input_names: set[str] = set()
        self._load_attempted = False
        self._available = False

    @property
    def model_path(self) -> Path:
        assert self.config.model_dir is not None
        return self.config.model_dir / self.config.embedding_file

    @property
    def tokenizer_path(self) -> Path:
        assert self.config.model_dir is not None
        return self.config.model_dir / "tokenizer.json"

    def is_model_cached(self) -> bool:
        return self.model_path.exists() and self.tokenizer_path.exists()

    def ensure_model_files(self, allow_download: bool | None = None) -> bool:
        """确保本地模型文件存在；仅在允许下载时联网拉取。"""
        if self.is_model_cached():
            return True
        do_download = self.config.auto_download_model if allow_download is None else allow_download
        if not do_download:
            return False

        try:
            from huggingface_hub import hf_hub_download

            assert self.config.model_dir is not None
            self.config.model_dir.mkdir(parents=True, exist_ok=True)
            hf_hub_download(
                repo_id=self.config.embedding_repo,
                filename="tokenizer.json",
                local_dir=str(self.config.model_dir),
            )
            hf_hub_download(
                repo_id=self.config.embedding_repo,
                filename=self.config.embedding_file,
                local_dir=str(self.config.model_dir),
            )
            return self.is_model_cached()
        except Exception as exc:
            logger.warning("Failed to download ONNX embedding model: %s", exc)
            return False

    def _lazy_load(self) -> bool:
        with self._lock:
            if self._load_attempted:
                return self._available
            self._load_attempted = True

            if not self.config.embedding_enabled:
                return False
            if not self.ensure_model_files():
                return False

            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                opts.log_severity_level = 3

                self._session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._input_names = {inp.name for inp in self._session.get_inputs()}

                tok = Tokenizer.from_file(str(self.tokenizer_path))
                tok.enable_truncation(max_length=512)
                tok.enable_padding(pad_id=0, pad_token="[PAD]")
                self._tokenizer = tok
                self._available = True
            except Exception as exc:
                logger.warning("Failed to load ONNX embedding model, falling back to BM25: %s", exc)
                self._session = None
                self._tokenizer = None
                self._available = False
            return self._available

    @property
    def available(self) -> bool:
        return self._lazy_load()

    def encode(self, texts: Iterable[str], is_query: bool = False) -> np.ndarray | None:
        """批量编码文本为 L2 归一化 float32 向量；不可用时返回 None。"""
        text_list = [str(t).strip() for t in texts]
        if not text_list:
            return np.zeros((0, 0), dtype=np.float32)
        if not self._lazy_load():
            return None

        assert self._tokenizer is not None and self._session is not None
        prefix = _resolve_query_prefix(self.config.embedding_repo)
        prepared = [(prefix + t) if (is_query and prefix) else t for t in text_list]
        with self._lock:
            encodings = self._tokenizer.encode_batch(prepared)

            input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
            attention_mask = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)

            feeds: dict[str, np.ndarray] = {}
            if "input_ids" in self._input_names:
                feeds["input_ids"] = input_ids
            if "attention_mask" in self._input_names:
                feeds["attention_mask"] = attention_mask
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            outputs = self._session.run(None, feeds)
            output_names = [out.name for out in self._session.get_outputs()]

        # 优先使用 sentence_embedding；否则取 last_hidden_state 的 CLS 向量（BGE 标准）
        if "sentence_embedding" in output_names:
            emb = outputs[output_names.index("sentence_embedding")]
        else:
            token_embs = outputs[0]
            if token_embs.ndim == 3:
                emb = token_embs[:, 0, :]
            else:
                emb = token_embs

        return _l2_normalize(np.asarray(emb, dtype=np.float32))

    def encode_one(self, text: str, is_query: bool = False) -> np.ndarray | None:
        res = self.encode([text], is_query=is_query)
        if res is None or len(res) == 0:
            return None
        return res[0]
