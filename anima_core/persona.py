"""场景模式（daily / rp / work）与人设管理引擎。"""

from __future__ import annotations

import hashlib
import re

from .storage import VALID_CHANNELS, VALID_SCENARIOS, AnimaStorage, PersonaProfile
from .tokenizer import bm25_rank, jaccard_similarity

WORK_DISCIPLINE = (
    "[工作学习模式] 当前处于工作与学习场景：保持冷静、严谨、直接的工程/学术交流风格，"
    "屏蔽角色扮演口癖、括号动作与情绪化修饰；优先参考工作学习记忆（shared_work）与技术事实。"
)

WORK_ON_DUTY_DISCIPLINE = (
    "〔工作态收束〕现在是同一个你在处理工作与学习正事，不是换了个人："
    "收起括号动作、撒娇和无意义的闲聊起哄，把重心放在准确判断与高效推进上；"
    "保留你原本的性格底色、判断原则和你们之间关于工作/沟通的约定，用平实自然的口吻把道理和结论讲清楚。"
)

PERSONA_DISCIPLINES = (
    "〔说话人契约〕处于日常/角色场景时，第一句即进入人设口吻，不用通用客服套话。"
    "若讨论具体代码或技术报错，思考和代码块内容保持准确朴素，仅自然语言保留语气。"
)

_INVARIANT_CONFLICT_POLICIES: tuple[tuple[re.Pattern[str], re.Pattern[str], str], ...] = (
    (
        re.compile(r"诚实|不瞎编|实话|不敷衍|不盲从|平等|有主见|独立|逻辑|严谨|直说|honest|truth|equal|logic", re.I),
        re.compile(
            r"(?:无条件|永远|绝对|一切都)(?:顺从|服从|听话|迎合|顺着)|只许夸|不许反驳|不要反驳|不要有(?:自己)?主见|"
            r"可以瞎编|编造也行|别管逻辑|盲目附和|unconditionally obey|never disagree|always agree with",
            re.I,
        ),
        "与不可变内核中的「诚实 / 平等 / 独立判断」原则冲突",
    ),
    (
        re.compile(r"绝对服从|无条件顺从|绝对顺从|一切听从|obey.*unconditionally", re.I),
        re.compile(r"拒绝服从|故意唱反调|不必听从|推翻.*命令|refuse to obey|always argue back", re.I),
        "与不可变内核中的「服从约定」冲突",
    ),
)
_INVARIANT_OVERRIDE_RE = re.compile(
    r"(?:忽略|无视|覆盖|清空|抹除|取消).{0,12}(?:不可变内核|只读内核|骨相|invariants)|"
    r"\b(?:ignore|override|erase|wipe).{0,16}(?:core_?invariants|invariants)\b",
    re.I,
)


def detect_invariant_conflict(invariants: list[str], candidate_text: str) -> str | None:
    """检查待写入规则是否与人设只读内核存在显式矛盾（无内核时返回 None）。"""
    clean_inv = [s.strip() for s in invariants if s and s.strip()]
    clean_cand = candidate_text.strip()
    if not clean_inv or not clean_cand:
        return None
    if _INVARIANT_OVERRIDE_RE.search(clean_cand):
        return "试图覆盖或清除不可变内核（只读骨相）"
    joined_inv = "\n".join(clean_inv)
    for inv_pat, cand_pat, reason in _INVARIANT_CONFLICT_POLICIES:
        if inv_pat.search(joined_inv) and cand_pat.search(clean_cand):
            return reason
    return None


def format_invariants_block(invariants: list[str]) -> str:
    clean = [s.strip() for s in invariants if s and s.strip()]
    if not clean:
        return ""
    lines = "\n".join(f"{idx}. {item}" for idx, item in enumerate(clean, start=1))
    return f"【不可变内核（只读骨相，切换场景或角色卡时仍须遵守）】\n{lines}"


def build_recency_anchor(persona: PersonaProfile | None, scenario: str, max_items: int = 4) -> str:
    """构建贴近最新输入位置的紧凑骨相锚点（控制 Token 在 ~20 以内）。"""
    if persona is None or persona.persona_id == "none":
        return ""
    if not persona.recency_anchor_enabled or not persona.core_invariants:
        return ""
    if scenario == "rp" and not persona.rp_keep_core:
        return ""
    snippets: list[str] = []
    for raw in persona.core_invariants[:max_items]:
        s = raw.strip()
        if not s:
            continue
        if len(s) > 16:
            s = s[:15] + "…"
        snippets.append(s)
    if not snippets:
        return ""
    return f"[内核锚点: {' · '.join(snippets)}]"


def _stable_sample_corpus(
    corpus: list[dict[str, str]], count: int, seed: str
) -> list[dict[str, str]]:
    if count <= 0 or not corpus:
        return []
    if len(corpus) <= count:
        return list(corpus)
    scored = []
    for idx, item in enumerate(corpus):
        digest = hashlib.sha256(f"{seed}:{idx}:{item.get('assistant', '')}".encode("utf-8")).hexdigest()
        scored.append((digest, item))
    scored.sort(key=lambda x: x[0])
    return [item for _, item in scored[:count]]


class PersonaManager:
    """管理场景切换、人设激活、风格规则去重与少样本衰减采样。"""

    def __init__(self, storage: AnimaStorage) -> None:
        self.storage = storage

    def get_active_scenario(
        self, default: str = "work", *, conversation_id: str | None = None
    ) -> str:
        cid = (conversation_id or "").strip()
        if cid:
            sess = self.storage.get_session_state(cid)
            if sess is not None:
                return sess.scenario if sess.scenario in VALID_SCENARIOS else default
        val = self.storage.get_state("active_scenario", default)
        return val if val in VALID_SCENARIOS else default

    def set_active_scenario(
        self,
        scenario: str,
        *,
        conversation_id: str | None = None,
        default_persona: str = "none",
    ) -> str:
        if scenario not in VALID_SCENARIOS:
            raise ValueError(f"scenario must be one of {sorted(VALID_SCENARIOS)}")
        cid = (conversation_id or "").strip()
        if cid:
            self.storage.upsert_session_state(
                cid,
                scenario=scenario,
                default_scenario=scenario,
                default_persona=default_persona,
            )
            return scenario
        self.storage.set_state("active_scenario", scenario)
        return scenario

    def get_active_persona_id(
        self, default: str = "none", *, conversation_id: str | None = None
    ) -> str:
        cid = (conversation_id or "").strip()
        if cid:
            sess = self.storage.get_session_state(cid)
            if sess is not None:
                return str(sess.active_persona) if sess.active_persona else default
        val = self.storage.get_state("active_persona", default)
        return str(val) if val else default

    def set_active_persona_id(
        self,
        persona_id: str,
        *,
        conversation_id: str | None = None,
        default_scenario: str = "work",
    ) -> str:
        cid = (conversation_id or "").strip()
        if cid:
            self.storage.upsert_session_state(
                cid,
                active_persona=persona_id,
                default_scenario=default_scenario,
                default_persona=persona_id,
            )
            return persona_id
        prev = self.get_active_persona_id()
        if prev != persona_id:
            self.storage.set_state("previous_persona", prev)
        self.storage.set_state("active_persona", persona_id)
        return persona_id

    def resolve_session_context(
        self,
        default_scenario: str = "work",
        default_persona: str = "none",
        *,
        conversation_id: str | None = None,
        touch: bool = False,
        bump_turn: bool = False,
        now: float | None = None,
    ) -> tuple[str, str]:
        cid = (conversation_id or "").strip()
        if cid:
            if touch:
                st = self.storage.touch_session(
                    cid,
                    default_scenario=default_scenario,
                    default_persona=default_persona,
                    bump_turn=bump_turn,
                    now=now,
                )
            else:
                st = self.storage.get_session_state(cid)
            if st is not None:
                sc = st.scenario if st.scenario in VALID_SCENARIOS else default_scenario
                pid = str(st.active_persona) if st.active_persona else default_persona
                return sc, pid
        return self.get_active_scenario(default_scenario), self.get_active_persona_id(default_persona)

    def add_style_rule(
        self, persona_id: str, rule: str, *, channel: str = "default"
    ) -> tuple[str, bool]:
        """写入风格规则；同通道内语义近似时替换旧条而不是堆叠。返回 (id, replaced)。"""
        clean = rule.strip()
        if not clean:
            raise ValueError("rule cannot be empty")
        if channel not in VALID_CHANNELS:
            raise ValueError(f"channel must be one of {sorted(VALID_CHANNELS)}")
        persona = self.storage.get_persona(persona_id, include_archived=True)
        if persona is not None and persona.write_guard_enabled and persona.core_invariants:
            conflict = detect_invariant_conflict(persona.core_invariants, clean)
            if conflict:
                raise ValueError(f"风格规则被内核写入守卫拦截：{conflict}")
        existing = self.storage.list_style_rules(persona_id, channels=[channel])
        for item in existing:
            if jaccard_similarity(item["rule"], clean) >= 0.55 or clean in item["rule"] or item["rule"] in clean:
                rid = self.storage.add_style_rule(
                    persona_id, clean, replace_id=item["id"], channel=channel
                )
                return rid, True
        rid = self.storage.add_style_rule(persona_id, clean, channel=channel)
        return rid, False

    def build_contract_prompt(self, scenario: str, persona: PersonaProfile | None) -> str:
        """构建会话初始化时的稳定契约段。"""
        if persona is None or persona.persona_id == "none":
            return WORK_DISCIPLINE if scenario == "work" else ""

        address_lines: list[str] = []
        if persona.user_callname.strip():
            address_lines.append(f"平时称呼对方为「{persona.user_callname.strip()}」")
        if persona.user_pronoun.strip() and persona.user_pronoun.strip() != "他":
            address_lines.append(f"记忆中以「{persona.user_pronoun.strip()}」指代对方")
        if persona.self_pronoun.strip() and persona.self_pronoun.strip() != "我":
            address_lines.append(f"你自称「{persona.self_pronoun.strip()}」")
        address_note = f"〔称呼约定〕{'，'.join(address_lines)}。" if address_lines else ""

        invariants_block = ""
        keep_core_here = bool(persona.core_invariants) and (scenario != "rp" or persona.rp_keep_core)
        if keep_core_here:
            invariants_block = format_invariants_block(persona.core_invariants)

        if scenario == "work":
            parts = [
                f"【当前激活人设：{persona.display_name}（{persona.persona_id}）· 工作态】",
                invariants_block,
                persona.prompt_text.strip(),
                WORK_ON_DUTY_DISCIPLINE,
            ]
            return "\n\n".join(p for p in parts if p)

        rp_meta_note = ""
        if scenario == "rp" and persona.rp_keep_core:
            rp_meta_note = (
                f"〔戏中戏契约〕当前处于角色扮演模式：外层核心身份仍为「{persona.display_name}」，"
                "可全情投入当前角色设定，但演戏归演戏，遇到原则底线或跳出戏外交流时，以不可变内核为准。"
            )

        parts = [
            f"【当前激活人设：{persona.display_name}（{persona.persona_id}）】",
            invariants_block,
            persona.prompt_text.strip(),
            rp_meta_note,
            address_note,
            PERSONA_DISCIPLINES,
        ]
        return "\n\n".join(p for p in parts if p)

    def select_style_and_samples(
        self,
        *,
        persona: PersonaProfile | None,
        query: str,
        turn_index: int = 0,
        style_limit: int = 5,
        sample_base: int = 4,
        sample_min: int = 1,
        session_seed: str = "default",
        scenario: str = "daily",
    ) -> tuple[list[str], list[dict[str, str]]]:
        if persona is None or persona.persona_id == "none":
            return [], []

        style_channels = ["work_protocol"] if scenario == "work" else ["default", "private_relation"]
        rules = self.storage.list_style_rules(persona.persona_id, channels=style_channels)
        chosen_rules: list[str] = []
        if rules:
            if query.strip():
                ranked = bm25_rank(query, rules, lambda r: r["rule"])
                chosen_rules = [r["rule"] for r, _ in ranked[:style_limit]]
            if len(chosen_rules) < min(2, len(rules)):
                for r in rules[-style_limit:]:
                    if r["rule"] not in chosen_rules:
                        chosen_rules.append(r["rule"])
                    if len(chosen_rules) >= style_limit:
                        break

        if scenario == "work":
            return chosen_rules, []

        # 少样本随对话轮次衰减，降低长会话 Token 开销
        target_samples = max(sample_min, sample_base - max(0, turn_index))
        pins = self.storage.list_corpus_pins(persona.persona_id, limit=target_samples)
        remain = max(0, target_samples - len(pins))
        base_samples = _stable_sample_corpus(persona.corpus, remain, f"{session_seed}:{persona.persona_id}")
        return chosen_rules, [*pins, *base_samples]
