"""Guarded Conversational Follow-Up Coreference (Phase 6+ Enhancement #3).

Resolves follow-up references (`"it"`, `"its"`, `"that method"`, `"What about X?"`) against recent
non-refused conversation turns ONLY when the new question actually contains an unresolved
reference. Self-contained and default queries exit in sub-millisecond time with zero overhead and
follow the exact canonical retrieval/generation flow.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from src.retrieval.subject_gate import extract_subject_names, normalize_phrase

_EXPLETIVE_ADJ = (
    r"(?:hard|difficult|important|necessary|essential|possible|impossible|easier|easy|"
    r"faster|slower|better|worse|common|useful|critical|crucial|infeasible|expensive|cheap|clear|true)"
)
_DUMMY_IT_RE = re.compile(
    rf"\bit\s+(?:is|was|becomes?|seems?|appears?|remains?|would\s+be|can\s+be|may\s+be|might\s+be)"
    rf"\s+(?:not\s+)?(?:so\s+|very\s+|quite\s+|too\s+)?{_EXPLETIVE_ADJ}\b"
    rf"|\b(?:is|was|becomes?|seems?|appears?|remains?)\s+it\s+(?:not\s+)?(?:so\s+|very\s+|quite\s+|too\s+)?{_EXPLETIVE_ADJ}\b"
    rf"|\bit\s+(?:takes|requires|helps|depends|seems|appears|means)\b",
    re.IGNORECASE,
)

_ELLIPTICAL_OR_LEADING_RE = re.compile(
    r"^\s*(?:"
    r"(?:what|how)\s+about\b"
    r"|(?:and\s+)?(?:what|how|why|when|where)\s+(?:does|do|did|is|are|was|were|can|could|would|should)\s+"
    r"(?:it|its|they|them|their|this|that|these|those)\b"
    r"|(?:and\s+)?(?:why\s+so|tell\s+me\s+more|explain\s+more|go\s+deeper|elaborate|more\s+details?)\b"
    r"|(?:compare|contrast)\s+(?:it|them|this|that|these|those)\b"
    r")",
    re.IGNORECASE,
)

_DEMONSTRATIVE_REF_RE = re.compile(
    r"\b(?:"
    r"the\s+previous|the\s+earlier|the\s+above|mentioned\s+(?:above|earlier|before)|in\s+the\s+previous|from\s+above|"
    r"(?:that|this)\s+(?:method|model|paper|architecture|technique|mechanism|approach|equation|formula|"
    r"attention|layer|bottleneck|system|framework|algorithm|variant|design)|"
    r"(?:those|these)\s+(?:methods|models|papers|techniques|mechanisms|approaches|variants)"
    r")\b",
    re.IGNORECASE,
)

_COMPARISON_PRONOUN_RE = re.compile(
    r"\b(?:compare|compared|comparing|contrast|contrasted|versus|vs\.?|"
    r"improve(?:s|d|ing)?\s+(?:on|upon|over)|build(?:s|ing)?\s+(?:on|upon)|built\s+(?:on|upon)|"
    r"differ(?:s|ed|ing)?\s+from|extend(?:s|ed|ing)?|replace(?:s|d|ing)?|outperform(?:s|ed|ing)?|"
    r"faster\s+than|better\s+than|similar\s+to|different\s+from)\s+"
    r"(?:it|its|them|that|those|this|these)\b",
    re.IGNORECASE,
)

_PRONOUN_RE = re.compile(r"\b(it|its|they|them|their|the\s+former|the\s+latter)\b", re.IGNORECASE)

_TECH_ENTITY_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"FlashAttention(?:[-\s]?\d+)?|DeepSeek(?:-[A-Za-z0-9.]+)+|Llama(?:[-\s]?\d+)?|GPT-\S+|Gemma\s*\d+|"
    r"RMSNorm|LayerNorm|Pre-LN|Post-LN|Pre-RMSNorm|SwiGLU|GeGLU|ReGLU|"
    r"MLA|GQA|MQA|MHA|NSA|DSA|RoPE|YaRN|ProLong|ALiBi|RLHF|RLAIF|DPO|PPO|GRPO|DAPO|GSPO|OAPL|"
    r"AWQ|PagedAttention|RadixAttention|vLLM|SGLang|EAGLE-?\d*|Chinchilla|InstructGPT|Transformer|mHC|AttnRes|Engram"
    r")(?![A-Za-z0-9_])",
)

_LEADING_WH_OR_VERB = {
    "what", "how", "why", "which", "where", "when", "who",
    "does", "do", "did", "is", "are", "was", "were", "can", "could", "would", "should",
    "compare", "contrast", "explain", "describe", "list", "trace", "connect", "give", "show", "tell",
    "in", "on", "for", "with", "under", "across", "during", "while", "since", "although", "if",
}
_CAP_SUBJECT_RE = re.compile(r"\b[A-Z][A-Za-z0-9\-]{1,24}(?:\s+[A-Z0-9][A-Za-z0-9\-]{1,18})*\b")

COREF_SYSTEM_PROMPT = (
    "You rewrite conversational follow-up questions about LLM architecture research into self-contained standalone questions.\n"
    "Rules:\n"
    "1. Replace ONLY unresolved pronouns/references (like 'it', 'its', 'they', 'that method', 'What about X?') "
    "with the concrete entity/topic from the recent conversation.\n"
    "2. Preserve EVERY model name, version number, acronym, and symbol from the new question verbatim (never drop unindexed models like Llama 5 or GPT-4).\n"
    "3. If the new question is already self-contained or is unrelated/off-topic, return the new question unchanged.\n"
    "4. Output ONLY the single rewritten question on one line with no quotes, prefix, or explanation."
)


class ConversationTurn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer_summary: str = Field(default="", max_length=800)
    resolved_entities: List[str] = Field(default_factory=list)
    refused: bool = False


@dataclass
class CoreferenceResult:
    original_question: str
    resolved_question: str
    rewritten: bool = False
    reason: str = ""
    antecedent_entities: List[str] = field(default_factory=list)
    latency_ms: float = 0.0


def _valid_history(history: Sequence[ConversationTurn]) -> List[ConversationTurn]:
    return [t for t in (history or ()) if not t.refused and t.question and t.question.strip()]


def _entity_spans_in_question(question: str, resolver: Any = None) -> List[Tuple[int, int, str]]:
    spans: List[Tuple[int, int, str]] = []
    if resolver is not None and hasattr(resolver, "alias_to_ids"):
        try:
            q_low = question.lower()
            for alias, eids in resolver.alias_to_ids.items():
                if not alias or len(alias) < 2 or all(str(eid).startswith("paper::") for eid in eids):
                    continue
                if alias not in q_low:
                    continue
                m_al = re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", q_low)
                if m_al:
                    spans.append((m_al.start(), m_al.end(), alias))
        except Exception:
            pass

    for name in extract_subject_names(question):
        pat = re.escape(name).replace(r"\ ", r"[ -]?")
        m = re.search(pat, question, re.IGNORECASE)
        if m:
            spans.append((m.start(), m.end(), name))

    for m in _TECH_ENTITY_RE.finditer(question):
        spans.append((m.start(), m.end(), m.group(0)))

    for m in _CAP_SUBJECT_RE.finditer(question):
        phrase = m.group(0)
        first_word = phrase.split()[0].lower()
        if m.start() <= 2 and first_word in _LEADING_WH_OR_VERB:
            continue
        if first_word in _LEADING_WH_OR_VERB:
            continue
        spans.append((m.start(), m.end(), phrase))

    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    merged: List[Tuple[int, int, str]] = []
    for start, end, lbl in spans:
        if merged and start < merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end, normalize_phrase(lbl))
            continue
        merged.append((start, end, normalize_phrase(lbl)))
    return merged


def _dummy_it_spans(question: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for m in _DUMMY_IT_RE.finditer(question):
        m_it = re.search(r"\bit\b", m.group(0), re.IGNORECASE)
        if m_it:
            s = m.start() + m_it.start()
            spans.append((s, s + 2))
    return spans


def _is_in_spans(idx: int, spans: Sequence[Tuple[int, int]]) -> bool:
    return any(s <= idx < e for s, e in spans)


def needs_coreference(
    question: str,
    history: Sequence[ConversationTurn],
    resolver: Any = None,
) -> Tuple[bool, str]:
    """Return (True, reason) iff `question` has an unresolved reference requiring `history`."""
    if not _valid_history(history):
        return False, ""
    q = (question or "").strip()
    if not q:
        return False, ""

    dummy_spans = _dummy_it_spans(q)
    m_lead = _ELLIPTICAL_OR_LEADING_RE.search(q)
    if m_lead:
        m_it = re.search(r"\bit\b", m_lead.group(0), re.IGNORECASE)
        if not (m_it and _is_in_spans(m_lead.start() + m_it.start(), dummy_spans)):
            return True, "elliptical_or_leading_reference"

    if _DEMONSTRATIVE_REF_RE.search(q):
        return True, "demonstrative_reference"

    entity_spans = _entity_spans_in_question(q, resolver=resolver)
    distinct_ents = {lbl.lower() for _, _, lbl in entity_spans}

    if _COMPARISON_PRONOUN_RE.search(q) and len(distinct_ents) < 2:
        return True, "comparison_with_pronoun"

    for m in _PRONOUN_RE.finditer(q):
        if m.group(1).lower() == "it" and _is_in_spans(m.start(), dummy_spans):
            continue
        has_prior_entity = any(start < m.start() for start, _, _ in entity_spans)
        if not has_prior_entity:
            return True, "unresolved_pronoun"
        return False, ""

    return False, ""


def _pick_antecedent(history: Sequence[ConversationTurn]) -> Tuple[Optional[str], List[str]]:
    for turn in reversed(_valid_history(history)):
        cands = [e.strip() for e in turn.resolved_entities if e and not str(e).startswith("paper::")]
        if cands:
            return cands[0], cands[:4]
        subj = extract_subject_names(turn.question)
        if subj:
            return subj[0], subj[:4]
        tech = [m.group(0) for m in _TECH_ENTITY_RE.finditer(turn.question)]
        if tech:
            return tech[0], list(dict.fromkeys(tech))[:4]
        caps = [
            m.group(0)
            for m in _CAP_SUBJECT_RE.finditer(turn.question)
            if m.group(0).split()[0].lower() not in _LEADING_WH_OR_VERB
        ]
        if caps:
            return caps[0], list(dict.fromkeys(caps))[:4]
    return None, []


def deterministic_rewrite(question: str, history: Sequence[ConversationTurn]) -> Tuple[str, List[str]]:
    """Expand unresolved follow-up pronouns/demonstratives deterministically using the latest turn."""
    q = (question or "").strip()
    ant, ants = _pick_antecedent(history)
    if not ant or not q:
        return q, []

    ellip = re.match(r"^\s*(?:what|how)\s+about\s+([^?.!]+)[?.!]*$", q, re.IGNORECASE)
    if ellip:
        target = ellip.group(1).strip()
        if target:
            return f"How does {target} compare to {ant}?", ants

    if re.match(r"^\s*(?:can\s+you\s+elaborate|elaborate|tell\s+me\s+more|explain\s+more|go\s+deeper|more\s+details?)[?.!]*$", q, re.I):
        return f"Explain {ant} in more detail.", ants

    if re.match(r"^\s*(?:and\s+)?why(?:\s+so)?[?.!]*$", q, re.I):
        return f"Explain why {ant} works and what problem it solves.", ants

    out = re.sub(r"^\s*and\s+(?=(?:what|how|why|when|where|does|do|did|is|are|compare|contrast)\b)", "", q, flags=re.I)
    if out and out[0].islower():
        out = out[0].upper() + out[1:]

    poss = f"{ant}'" if ant.endswith("s") else f"{ant}'s"
    out = re.sub(r"\b(?:its|their)\b", poss, out, flags=re.IGNORECASE)
    out = _DEMONSTRATIVE_REF_RE.sub(ant, out)

    dummy_spans = _dummy_it_spans(out)
    pieces: List[str] = []
    last = 0
    for m in re.finditer(r"\b(?:it|they|them|the\s+former|the\s+latter)\b", out, re.IGNORECASE):
        if m.group(0).lower() == "it" and _is_in_spans(m.start(), dummy_spans):
            continue
        pieces.append(out[last : m.start()])
        pieces.append(ant)
        last = m.end()
    pieces.append(out[last:])
    rewritten = "".join(pieces)
    rewritten = re.sub(r"\s{2,}", " ", rewritten).strip()
    return rewritten, ants


class GeminiCoreferenceRewriter:
    """Live Gemini API follow-up rewriter using `interactions.create(store=False)` and shared governor."""

    def __init__(self, client: Any = None, model: Optional[str] = None, governor: Any = None) -> None:
        from src.config import settings

        self.model = model or settings.router_model
        self.name = self.model
        self._client = client
        self.governor = governor

    @property
    def client(self) -> Any:
        if self._client is None:
            from src.config import settings

            if not settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is not set.")
            from google import genai

            self._client = genai.Client(api_key=settings.gemini_api_key)
        return self._client

    def rewrite(self, question: str, history: Sequence[ConversationTurn]) -> str:
        from src.config import settings
        from src.ingestion.chunker import estimate_tokens
        from src.ingestion.rate_limiter import get_governor
        from src.usage import interaction_usage, record_usage

        turns_txt = []
        for idx, t in enumerate(_valid_history(history)[-3:], start=1):
            ents = ", ".join(t.resolved_entities[:6]) or "none"
            ans = (t.answer_summary or "").strip().replace("\n", " ")[:220]
            turns_txt.append(f"Turn {idx} Question: {t.question}\nTurn {idx} Entities: {ents}\nTurn {idx} Answer snippet: {ans}")
        prompt = "\n\n".join(turns_txt) + f"\n\nNew Question: {question}"

        governor = self.governor or get_governor()
        est = estimate_tokens(COREF_SYSTEM_PROMPT) + estimate_tokens(prompt) + 80
        waited = governor.wait_needed(self.model, est)
        interaction, model = governor.call_with_fallback(
            settings.text_model_chain(self.model),
            lambda m: self.client.interactions.create(
                model=m,
                system_instruction=COREF_SYSTEM_PROMPT,
                input=prompt,
                store=False,
            ),
            est,
            actual_tokens=lambda i: interaction_usage(i)[2],
        )
        inp, out_tok, _ = interaction_usage(interaction)
        record_usage("router", model, inp, out_tok, requests=1, waited_s=waited)
        text = (getattr(interaction, "output_text", None) or "").strip()
        if "\n" in text:
            text = text.splitlines()[0].strip()
        text = text.strip("`\"' ")
        return text


def resolve_follow_up(
    question: str,
    history: Sequence[ConversationTurn],
    *,
    resolver: Any = None,
    rewriter: Optional[Any] = None,
) -> CoreferenceResult:
    """Resolve `question` against `history` only when `needs_coreference` triggers."""
    t0 = time.perf_counter()
    q = (question or "").strip()
    valid_hist = _valid_history(history)
    if not valid_hist or not q:
        return CoreferenceResult(original_question=question, resolved_question=question, rewritten=False)

    needed, reason = needs_coreference(q, valid_hist, resolver=resolver)
    if not needed:
        return CoreferenceResult(
            original_question=question,
            resolved_question=question,
            rewritten=False,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
        )

    _, ants = _pick_antecedent(valid_hist)
    resolved = ""
    if rewriter is not None:
        try:
            candidate = str(rewriter.rewrite(q, valid_hist) or "").strip()
            if candidate and len(candidate) <= max(len(q) * 3, 280):
                # Never allow LLM rewrite to accidentally drop explicit versioned/external models (e.g. Llama 5).
                orig_subjs = extract_subject_names(q)
                cand_norm = normalize_phrase(candidate)
                if all(normalize_phrase(s) in cand_norm for s in orig_subjs):
                    resolved = candidate
        except Exception:
            resolved = ""

    if not resolved:
        resolved, det_ants = deterministic_rewrite(q, valid_hist)
        ants = ants or det_ants

    if not resolved:
        resolved = q

    rewritten = resolved.strip().lower() != q.lower()
    return CoreferenceResult(
        original_question=question,
        resolved_question=resolved if rewritten else question,
        rewritten=rewritten,
        reason=reason if rewritten else "",
        antecedent_entities=ants if rewritten else [],
        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
    )
