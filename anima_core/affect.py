"""多维情感状态机：Plutchik 8 维情绪 + 亲密/防备关系维度 + 基线半衰期回落。"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from .storage import AnimaStorage

AFFECT_DIMS = (
    "joy",
    "trust",
    "anticipation",
    "surprise",
    "sadness",
    "fear",
    "anger",
    "disgust",
)

DIM_LABELS_ZH = {
    "joy": "愉悦",
    "trust": "信任",
    "anticipation": "在意/期待",
    "surprise": "惊讶/破防",
    "sadness": "失落",
    "fear": "慌张/紧张",
    "anger": "恼火/炸毛",
    "disgust": "嫌弃/抵触",
}

DEFAULT_BASELINE: dict[str, float] = {
    "joy": 0.35,
    "trust": 0.45,
    "anticipation": 0.40,
    "surprise": 0.15,
    "sadness": 0.12,
    "fear": 0.10,
    "anger": 0.10,
    "disgust": 0.10,
}

# 各维度半衰期（小时）：瞬间情绪如惊讶/慌张回落快，信任/失落回落慢
HALF_LIFE_HOURS: dict[str, float] = {
    "joy": 8.0,
    "trust": 36.0,
    "anticipation": 16.0,
    "surprise": 2.0,
    "sadness": 18.0,
    "fear": 4.0,
    "anger": 6.0,
    "disgust": 10.0,
}

# 情绪对冲矩阵：A 升高时对 B 的抑制系数
CROSS_INHIBITION: dict[str, dict[str, float]] = {
    "joy": {"sadness": 0.45, "anger": 0.40, "disgust": 0.35},
    "trust": {"fear": 0.35, "disgust": 0.40},
    "anger": {"joy": 0.45, "trust": 0.20},
    "sadness": {"joy": 0.40},
    "disgust": {"trust": 0.30, "joy": 0.25},
}

# 轻量规则感知（用于 Stop hook 快速无阻塞更新；细粒度更新优先走 MCP tool）
_POSITIVE_RE = re.compile(r"谢谢|辛苦|厉害|喜欢你|完美|开心|不错|干得好|好棒|夸你|夸奖|夸赞|笑死")
_POSITIVE_EN_RE = re.compile(
    r"\b(?:thanks|thank you|awesome|great job|well done|love you|amazing|nice work|good job|perfect|proud of you)\b",
    re.I,
)
_TEASE_RE = re.compile(r"大笨蛋|笨蛋|小呆瓜|呆子|呆头|猪头|猪蹄子|外号|脸红|破防|口是心非|嘴硬|傲娇|欺负")
_TEASE_EN_RE = re.compile(r"\b(?:dummy|baka|tsundere|blushing|teasing|stubborn)\b", re.I)
_RUDE_RE = re.compile(
    r"(?:^|[，,。！!\s])(?:你|快)?滚(?:蛋|开|吧|出去)?(?:$|[，,。！!\s])|给我滚|滚蛋|滚开|"
    r"闭嘴|(?:你|真|好|太|够)?蠢(?:货|猪|东西|死了)|笨蠢|"
    r"(?:你个|真是|就是个|纯|一整个)?废物(?!利用|处理|回收|分类|清理|排放|堆)|"
    r"讨厌你|烦死|(?:你|真|是不是)?有病(?!毒|理|例|症|因|历|房|菌|变)|去死"
)
_RUDE_EN_RE = re.compile(
    r"\b(?:shut up|fuck off|stfu|idiot|moron|get lost|hate you|you(?:'re| are) useless)\b",
    re.I,
)
_WARM_RE = re.compile(r"想你|陪我|晚安|早安|别走|抱歉|对不起|原谅")
_WARM_EN_RE = re.compile(
    r"\b(?:miss you|good night|goodnight|good morning|sorry|apologize|forgive me|stay with me)\b",
    re.I,
)


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


def _excerpt_trigger_text(text: str, max_len: int = 24) -> str:
    """提取简短具体的对话触发片段，去掉代码块与多余空白。"""
    cleaned = re.sub(r"```.*?```", " ", text or "", flags=re.DOTALL)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\r\n，,。！？!?.~～\"'“”")
    if not cleaned:
        return ""
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(1, max_len - 1)].rstrip() + "…"


@dataclass
class AffectSnapshot:
    persona_id: str
    dims: dict[str, float]
    affection: float
    guard: float
    last_reason: str
    updated_at: float
    last_event_at: float | None = None

    def to_dict(self) -> dict:
        return {
            "persona_id": self.persona_id,
            "dims": {k: round(v, 3) for k, v in self.dims.items()},
            "affection": round(self.affection, 3),
            "guard": round(self.guard, 3),
            "last_reason": self.last_reason,
            "updated_at": self.updated_at,
        }

    def format_mood_prose(
        self,
        baseline: dict[str, float] | None = None,
        *,
        lang: str = "zh",
        suppress_calm: bool = False,
    ) -> str:
        """把状态转译为纯自然语言心境描写（绝不暴露任何数值或仪表盘术语）。"""
        base = {**DEFAULT_BASELINE, **(baseline or {})}
        base_aff = float(base.get("affection", 0.45))
        base_grd = float(base.get("guard", 0.35))
        is_en = lang == "en"

        # 1. 关系底色（无数字）
        if is_en:
            if self.guard >= 0.65:
                stance = "Keeping some guard up"
                if self.affection >= 0.58:
                    stance += ", though secretly caring quite a bit"
            elif self.affection >= 0.70 and self.guard < 0.45:
                stance = "Close and candid, talking comfortably without much guard"
            elif self.affection <= 0.25:
                stance = "Guarded and keeping noticeable distance"
            elif self.guard <= 0.25:
                stance = "Relaxed and straightforward"
            else:
                stance = "Measured and observant"

            feel_map = {
                "joy": "feeling upbeat" if self.dims.get("joy", 0.0) < 0.72 else "in really good spirits",
                "trust": "feeling steady and trusting",
                "anticipation": "quietly invested and attentive",
                "surprise": "still a bit caught off guard",
                "sadness": "feeling a little down",
                "fear": "a bit tense and on edge",
                "anger": "still a bit prickly and annoyed" if self.dims.get("anger", 0.0) < 0.70 else "still simmering and easily irritated",
                "disgust": "a little put off and resistant",
            }
        else:
            if self.guard >= 0.65:
                stance = "表面仍端着几分架子"
                if self.affection >= 0.58:
                    stance += "，心里其实挺在意对方"
            elif self.affection >= 0.70 and self.guard < 0.45:
                stance = "对对方已经很熟稔坦诚，说话不用怎么设防"
            elif self.affection <= 0.25:
                stance = "对对方带着明显戒心与疏离"
            elif self.guard <= 0.25:
                stance = "状态比较放松，说话可以直率些"
            else:
                stance = "保持着自然的分寸与观察"

            feel_map = {
                "joy": "心情轻快" if self.dims.get("joy", 0.0) < 0.72 else "心情相当不错",
                "trust": "心里踏实，愿意信对方几分",
                "anticipation": "嘴上不说但心里有点上心",
                "surprise": "还带点刚被戳中或意外的劲儿",
                "sadness": "心里多少有点发闷失落",
                "fear": "有点慌张或绷着弦",
                "anger": "气还没完全顺，带着点刺" if self.dims.get("anger", 0.0) < 0.70 else "火气还压着，说话冲一点也正常",
                "disgust": "有些嫌弃和抵触",
            }

        # 2. 挑出最显著的 1~2 个内在情绪（相对基线确有明显偏离才触发），转为口语化体感（不写数值）
        salient = sorted(
            self.dims.items(),
            key=lambda kv: (kv[1] - base.get(kv[0], 0.2)) + 0.35 * kv[1],
            reverse=True,
        )
        mood_phrases: list[str] = []
        for k, v in salient:
            delta = v - base.get(k, 0.2)
            if delta >= 0.14 or (v >= 0.58 and delta >= 0.06):
                mood_phrases.append(feel_map[k])
            if len(mood_phrases) >= 2:
                break

        # 3. 近期触发原因：随后台时间流逝自然软化，久了已消化就不再反复挂嘴边
        max_shift = max(
            [abs(self.dims[k] - base.get(k, 0.2)) for k in AFFECT_DIMS]
            + [abs(self.affection - base_aff), abs(self.guard - base_grd)]
        )
        reason_clause = ""
        if self.last_reason:
            event_ts = self.last_event_at if self.last_event_at is not None else self.updated_at
            elapsed_hours = max(0.0, (self.updated_at - event_ts) / 3600.0)
            if elapsed_hours < 4.0 and max_shift >= 0.06:
                reason_clause = (
                    f"Still on mind: {self.last_reason}"
                    if is_en
                    else f"刚才的事还挂在心上：{self.last_reason}"
                )
            elif elapsed_hours < 48.0 and max_shift >= 0.10:
                reason_clause = (
                    f"Lingering feeling from earlier: {self.last_reason}"
                    if is_en
                    else f"前一阵子{self.last_reason}，心里还留着一点余波"
                )

        if suppress_calm and max_shift < 0.08 and not mood_phrases and not reason_clause:
            return ""

        parts = [stance]
        if mood_phrases:
            parts.append((", " if is_en else "，").join(mood_phrases))
        if reason_clause:
            parts.append(reason_clause)

        return ("; " if is_en else "；").join(parts)

    def format_prompt_line(self, baseline: dict[str, float] | None = None) -> str:
        """把状态转译为纯自然语言心境便签；平静且无事件时返回空串，绝不暴露数值。"""
        prose = self.format_mood_prose(baseline, lang="zh", suppress_calm=True)
        if not prose:
            return ""
        return f"【此刻心境】{prose}；（只作说话底色参考，不要把这段念出来，也别刻意照着演）"


class AffectEngine:
    """带基线半衰期与情绪对冲的多维情感状态机。"""

    def __init__(self, storage: AnimaStorage) -> None:
        self.storage = storage

    def _get_baseline(self, persona_id: str) -> tuple[dict[str, float], float, float]:
        persona = self.storage.get_persona(persona_id)
        custom = persona.affect_baseline if persona else {}
        dims = {k: _clamp(custom.get(k, DEFAULT_BASELINE[k])) for k in AFFECT_DIMS}
        base_affection = _clamp(custom.get("affection", 0.45))
        base_guard = _clamp(custom.get("guard", 0.35))
        return dims, base_affection, base_guard

    def get_state(self, persona_id: str, now: float | None = None) -> AffectSnapshot:
        """读取状态并实时计算时间半衰期回落。"""
        ts = now if now is not None else time.time()
        base_dims, base_affection, base_guard = self._get_baseline(persona_id)
        raw = self.storage.get_affect_raw(persona_id)
        if not raw:
            return AffectSnapshot(
                persona_id=persona_id,
                dims=base_dims,
                affection=base_affection,
                guard=base_guard,
                last_reason="",
                updated_at=ts,
            )

        elapsed_hours = max(0.0, (ts - raw["updated_at"]) / 3600.0)
        decayed: dict[str, float] = {}
        for k in AFFECT_DIMS:
            v0 = float(raw["dims"].get(k, base_dims[k]))
            b = base_dims[k]
            hl = HALF_LIFE_HOURS[k]
            decayed[k] = _clamp(b + (v0 - b) * (0.5 ** (elapsed_hours / hl)))

        # 关系维度回落极慢（半衰期 14 天），偏向长期沉淀
        aff = _clamp(base_affection + (raw["affection"] - base_affection) * (0.5 ** (elapsed_hours / 336.0)))
        grd = _clamp(base_guard + (raw["guard"] - base_guard) * (0.5 ** (elapsed_hours / 72.0)))

        return AffectSnapshot(
            persona_id=persona_id,
            dims=decayed,
            affection=aff,
            guard=grd,
            last_reason=raw["last_reason"],
            updated_at=ts,
            last_event_at=raw["updated_at"],
        )

    def apply_delta(
        self,
        persona_id: str,
        deltas: dict[str, float],
        *,
        affection_delta: float = 0.0,
        guard_delta: float = 0.0,
        reason: str = "",
        now: float | None = None,
    ) -> AffectSnapshot:
        """应用情绪变化量并执行跨维度抑制与落盘。"""
        ts = now if now is not None else time.time()
        snap = self.get_state(persona_id, now=ts)
        dims = dict(snap.dims)

        for k, dv in deltas.items():
            if k not in dims:
                continue
            dims[k] = _clamp(dims[k] + float(dv))
            if dv > 0 and k in CROSS_INHIBITION:
                for target, factor in CROSS_INHIBITION[k].items():
                    dims[target] = _clamp(dims[target] - float(dv) * factor)

        affection = _clamp(snap.affection + affection_delta)
        guard = _clamp(snap.guard + guard_delta)
        final_reason = reason.strip()[:120] if reason.strip() else snap.last_reason

        self.storage.save_affect_raw(
            persona_id=persona_id,
            dims=dims,
            affection=affection,
            guard=guard,
            last_reason=final_reason,
            updated_at=ts,
        )
        return AffectSnapshot(
            persona_id=persona_id,
            dims=dims,
            affection=affection,
            guard=guard,
            last_reason=final_reason,
            updated_at=ts,
            last_event_at=ts,
        )

    def quick_sense_turn(
        self,
        persona_id: str,
        user_text: str,
        *,
        assistant_output: str | None = None,
        now: float | None = None,
    ) -> AffectSnapshot | None:
        """供 Stop hook 毫秒级感知明显情绪信号；平淡对话不乱改状态，并尽量记录具体事件片段。"""
        text = user_text.strip()
        if not text:
            return None

        user_excerpt = _excerpt_trigger_text(text, max_len=24)
        asst_excerpt = _excerpt_trigger_text(assistant_output or "", max_len=20)
        if len(user_excerpt) <= 8 and asst_excerpt:
            ctx_hint = f"围绕「{asst_excerpt}」时对方说「{user_excerpt}」"
        elif user_excerpt:
            ctx_hint = f"对方说「{user_excerpt}」"
        else:
            ctx_hint = ""

        deltas: dict[str, float] = {}
        aff_d = 0.0
        grd_d = 0.0
        reasons: list[str] = []

        if _RUDE_RE.search(text) or _RUDE_EN_RE.search(text):
            deltas["anger"] = 0.22
            deltas["disgust"] = 0.14
            aff_d -= 0.03
            grd_d += 0.10
            reasons.append(f"{ctx_hint}（出言不客气）" if ctx_hint else "对方出言不客气")
        elif _TEASE_RE.search(text) or _TEASE_EN_RE.search(text):
            deltas["surprise"] = 0.16
            deltas["fear"] = 0.12
            deltas["anger"] = 0.10
            deltas["anticipation"] = 0.06
            grd_d += 0.06
            reasons.append(f"{ctx_hint}（拿话戳或打趣）" if ctx_hint else "被对方拿话戳或打趣")

        if _WARM_RE.search(text) or _WARM_EN_RE.search(text):
            deltas["trust"] = deltas.get("trust", 0.0) + 0.12
            deltas["anticipation"] = deltas.get("anticipation", 0.0) + 0.10
            aff_d += 0.02
            grd_d -= 0.05
            reasons.append(f"{ctx_hint}（表达关心或告别）" if ctx_hint else "对方表达了关心或告别")

        if _POSITIVE_RE.search(text) or _POSITIVE_EN_RE.search(text):
            deltas["joy"] = deltas.get("joy", 0.0) + 0.14
            deltas["trust"] = deltas.get("trust", 0.0) + 0.06
            aff_d += 0.015
            reasons.append(f"{ctx_hint}（得到对方认可）" if ctx_hint else "得到对方认可")

        if not deltas and aff_d == 0.0 and grd_d == 0.0:
            return None

        return self.apply_delta(
            persona_id,
            deltas,
            affection_delta=aff_d,
            guard_delta=grd_d,
            reason="；".join(reasons),
            now=now,
        )
