"""改良中文分词与标准 BM25 打分器（零外部依赖）。"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")

_ALNUM_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")

# 仅过滤极高频且无检索区分度的停用词；保留人称如“你/我/他”的组合 bigram
_STOPWORDS = frozenset({
    "的", "了", "吗", "呢", "啊", "吧", "呀", "哦", "嘛",
    "是", "在", "和", "与", "或", "及", "把", "被", "给",
    "这", "那", "就", "都", "也", "还", "很", "挺", "太",
    "一个", "一些", "什么", "怎么", "为什么", "因为", "所以",
    "如果", "虽然", "但是", "然后", "可以", "应该", "已经",
})


def tokenize(text: str, include_unigrams: bool = True) -> list[str]:
    """混合分词：英文/数字/标识符 + CJK 二元组（可选单字补充）。"""
    if not text:
        return []
    lowered = text.lower()
    tokens: list[str] = []

    for m in _ALNUM_RE.finditer(lowered):
        tok = m.group(0)
        if len(tok) >= 1 and tok not in _STOPWORDS:
            tokens.append(tok)

    for m in _CJK_RE.finditer(lowered):
        run = m.group(0)
        if len(run) == 1:
            if run not in _STOPWORDS:
                tokens.append(run)
            continue
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in _STOPWORDS:
                tokens.append(bg)
        if include_unigrams:
            for ch in run:
                if ch not in _STOPWORDS:
                    tokens.append(f"_{ch}")

    return tokens


def jaccard_similarity(a: str, b: str) -> float:
    """用于去重与近似冲突初筛的 Jaccard 相似度。"""
    sa = set(tokenize(a, include_unigrams=False))
    sb = set(tokenize(b, include_unigrams=False))
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    return inter / (len(sa) + len(sb) - inter)


def bm25_rank(
    query: str,
    docs: Iterable[T],
    text_of: Callable[[T], str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[T, float]]:
    """对候选文档计算 BM25 相关分，返回 (item, score) 降序列表（score > 0）。"""
    doc_list = list(docs)
    if not doc_list or not query.strip():
        return []

    q_tokens = tokenize(query, include_unigrams=True)
    if not q_tokens:
        return []

    # 去重查询词但区分 bigram 与单字权重（单字权重 0.35，防止噪声过大）
    q_weights: dict[str, float] = {}
    for tok in q_tokens:
        w = 0.35 if tok.startswith("_") else 1.0
        q_weights[tok] = max(q_weights.get(tok, 0.0), w)

    doc_counters: list[Counter[str]] = []
    doc_lens: list[int] = []
    df: Counter[str] = Counter()

    for item in doc_list:
        toks = tokenize(text_of(item), include_unigrams=True)
        c = Counter(toks)
        doc_counters.append(c)
        doc_lens.append(max(1, len(toks)))
        for tok in c.keys():
            df[tok] += 1

    n_docs = len(doc_list)
    avgdl = sum(doc_lens) / n_docs
    strong_q = {t for t in q_weights if not t.startswith("_")}
    unigram_q = {t for t in q_weights if t.startswith("_")}
    min_unigram_only = max(2, math.ceil(len(unigram_q) * 0.5)) if unigram_q else 1

    results: list[tuple[T, float]] = []
    for item, c, dl in zip(doc_list, doc_counters, doc_lens):
        score = 0.0
        strong_hits = 0
        unigram_hits = 0
        for tok, qw in q_weights.items():
            tf = c.get(tok, 0)
            if tf == 0:
                continue
            if tok.startswith("_"):
                unigram_hits += 1
            else:
                strong_hits += 1
            n_qi = df[tok]
            idf = math.log(1.0 + (n_docs - n_qi + 0.5) / (n_qi + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            tf_norm = (tf * (k1 + 1.0)) / denom
            score += qw * idf * tf_norm
        if score <= 0.0:
            continue
        # 防止仅因单个高频汉字（如“德拉科妮娅”撞上“科学”的“科”）把无关文档拉入召回
        if strong_hits == 0 and strong_q and unigram_hits < min_unigram_only:
            continue
        results.append((item, score))

    results.sort(key=lambda x: x[1], reverse=True)
    return results
