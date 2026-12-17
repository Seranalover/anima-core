"""混合检索引擎：BM25 + ONNX 语义向量 + RRF 融合 + 时间鲜活度与重要度加权。"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .embeddings import LocalOnnxEmbedder
from .storage import MemoryRecord
from .tokenizer import bm25_rank, is_near_duplicate_text


@dataclass
class ScoredMemory:
    record: MemoryRecord
    score: float
    bm25_rank: int | None = None
    vector_score: float | None = None


def _memory_searchable_text(rec: MemoryRecord) -> str:
    if rec.tags:
        return f"{rec.text} {' '.join(rec.tags)}"
    return rec.text


_EPISTEMIC_WEIGHTS: dict[str, float] = {
    "stated": 1.0,
    "agreement": 1.0,
    "belief": 0.98,
    "unknown": 0.90,
    "inference": 0.78,
}


def _credibility_boost(rec: MemoryRecord) -> float:
    """可信度与认知性质微调因子：明确陈述/约定 > 有据归纳 > 来源未知 > 未核实推断。"""
    conf = max(0.0, min(1.0, float(rec.confidence)))
    conf_factor = 0.65 + 0.35 * conf
    ep_factor = _EPISTEMIC_WEIGHTS.get(rec.epistemic_type, 0.90)
    return conf_factor * ep_factor


def _freshness_boost(rec: MemoryRecord, now: float) -> float:
    """鲜活度与重要度因子：拉开长期记忆与陈旧碎片的时间衰减差距。"""
    ref_ts = max(rec.created_at, rec.updated_at)
    age_days = max(0.0, (now - ref_ts) / 86400.0)
    half_life = 30.0 if rec.tier == "episodic" else 180.0
    decay = 0.5 ** (age_days / half_life) if rec.tier != "core" else 1.0
    return 0.78 + 0.22 * rec.importance + 0.28 * decay


def hybrid_recall(
    *,
    query: str,
    candidates: list[MemoryRecord],
    embedder: LocalOnnxEmbedder | None,
    limit: int = 5,
    vector_threshold: float = 0.36,
    vector_solo_threshold: float = 0.42,
    min_score_ratio: float = 0.50,
    rrf_k: int = 40,
    scope_weights: dict[str, float] | None = None,
) -> list[ScoredMemory]:
    """对候选记忆执行 BM25 + 向量混合召回。"""
    if not candidates or limit <= 0:
        return []

    now = time.time()
    q = query.strip()
    if not q:
        ranked = sorted(
            candidates,
            key=lambda r: (r.importance * _credibility_boost(r), r.updated_at),
            reverse=True,
        )[:limit]
        return [ScoredMemory(record=r, score=r.importance * _credibility_boost(r)) for r in ranked]

    # 1. BM25 通道
    bm25_hits = bm25_rank(q, candidates, _memory_searchable_text)
    bm25_pos: dict[str, int] = {rec.id: idx + 1 for idx, (rec, _) in enumerate(bm25_hits)}

    # 2. 向量语义通道
    vec_pos: dict[str, int] = {}
    vec_scores: dict[str, float] = {}
    q_vec = embedder.encode_one(q, is_query=True) if embedder else None

    if q_vec is not None and q_vec.size > 0:
        scored_vecs: list[tuple[str, float]] = []
        for rec in candidates:
            if rec.embedding is None or rec.embedding.size != q_vec.size:
                continue
            sim = float(np.dot(q_vec, rec.embedding))
            vec_scores[rec.id] = sim
            req_thresh = vector_threshold if rec.id in bm25_pos else max(vector_threshold, vector_solo_threshold)
            if sim >= req_thresh:
                scored_vecs.append((rec.id, sim))
        scored_vecs.sort(key=lambda x: x[1], reverse=True)
        for idx, (mid, _) in enumerate(scored_vecs):
            vec_pos[mid] = idx + 1

    # 3. RRF 融合排序
    results: list[ScoredMemory] = []
    for rec in candidates:
        b_rank = bm25_pos.get(rec.id)
        v_rank = vec_pos.get(rec.id)
        if b_rank is None and v_rank is None:
            continue

        rrf = 0.0
        if b_rank is not None:
            rrf += 1.0 / (rrf_k + b_rank)
        if v_rank is not None:
            rrf += 1.15 / (rrf_k + v_rank)  # 略微偏向语义召回兜底同义表达

        final_score = (
            rrf
            * _freshness_boost(rec, now)
            * _credibility_boost(rec)
            * (scope_weights.get(rec.scope, 1.0) if scope_weights else 1.0)
        )
        # 确保单通道命中的有效结果不会被意外归零
        if math.isfinite(final_score) and final_score > 0:
            results.append(
                ScoredMemory(
                    record=rec,
                    score=final_score,
                    bm25_rank=b_rank,
                    vector_score=vec_scores.get(rec.id),
                )
            )

    results.sort(key=lambda s: s.score, reverse=True)
    if results and min_score_ratio > 0:
        cutoff = results[0].score * min_score_ratio
        results = [s for s in results if s.score >= cutoff]

    deduped: list[ScoredMemory] = []
    for item in results:
        duplicate = False
        for kept in deduped:
            vec_sim: float | None = None
            ea = item.record.embedding
            eb = kept.record.embedding
            if ea is not None and eb is not None and ea.size == eb.size and ea.size > 0:
                vec_sim = float(np.dot(ea, eb))
            if is_near_duplicate_text(
                item.record.text,
                kept.record.text,
                jaccard_threshold=0.70,
                overlap_threshold=0.72,
                vec_sim=vec_sim,
                vec_threshold=0.88,
            ):
                duplicate = True
                break
        if not duplicate:
            deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped
