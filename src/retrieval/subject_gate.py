"""Subject-Entity Verification Gate (Phase 5 fix #5, hardened in Rec #4).

Problem: an in-domain question about a model the corpus does not cover ("How many parameters does
GPT-4 have?") retrieves related-but-wrong chunks (GPT-3, DeepSeek) and gets a confident, cited,
wrong answer. The citation gate cannot catch this: every citation is valid, it just answers a
different question.

Rule: extract the named external models/systems the question is *about*, and refuse unless each
one appears in the active indexed corpus (chunk text). Supported forms include:
1. Versioned model names: a single model token (or known two-word prefix like "Flash Attention" /
   "Stable Diffusion") followed by a version/size token ("GPT-4", "GPT-4o", "Gemini 1.5",
   "Mixtral 8x22B", "Claude 3", "Mamba-2"). Four-digit years ("WMT 2014") and non-model
   precision/hardware/structural prefixes ("FP8", "INT4", "Pillar 2", "WMT14") are ignored.
2. OpenAI reasoning models ("OpenAI o1", "OpenAI o3", standalone "o3-mini").
3. A registry of well-known unversioned external model/system names (Claude, PaLM, Mamba,
   Switch Transformer, BERT-Large, ...).
Generic capitalized words (company names, "Transformer", benchmark names) are never extracted, so
"Meta's 2024 herd" or "DeepMind's recipe" are not refused for naming an organization.

The check is against the *indexed corpus*, not a hard-coded allow list: once a GPT-4 paper is
ingested, GPT-4 questions are answered.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, List, Sequence

_NON_MODEL_BASES = frozenset({
    # Precision / dtype / hardware / microarchitecture
    "fp", "bf", "int", "uint", "nf", "tf", "mxfp", "nvfp", "sm", "gb",
    "nvlink", "cuda", "pcie", "hbm", "sram", "dram", "tpu", "gpu", "cpu",
    # Structural / editorial / pipeline / generic ML nouns followed by a number
    "pillar", "pillars", "section", "sections", "chapter", "chapters",
    "table", "tables", "figure", "figures", "fig", "equation", "equations", "eq",
    "appendix", "algorithm", "theorem", "lemma", "proposition", "corollary",
    "part", "parts", "phase", "phases", "stage", "stages", "step", "steps",
    "pass", "turn", "turns", "tier", "tiers", "pattern", "patterns",
    "block", "blocks", "layer", "layers", "head", "heads", "group", "groups",
    "hop", "hops", "rank", "ranks", "window", "windows", "top", "version",
    "model", "paper", "papers", "chunk", "chunks", "token", "tokens",
    "bit", "bits", "level", "levels", "type", "types", "class",
    "benchmark", "benchmarks", "task", "tasks", "track", "split",
    "run", "runs", "seed", "epoch", "epochs", "batch", "case", "item",
    "question", "query", "prompt", "shot", "way", "gram", "ngram", "ngrams",
    "attention", "transformer", "transformers",
    # Common benchmark datasets with numeric suffixes (WMT14, MMLU-Pro, GSM8K, etc.)
    "wmt", "mmlu", "gsm", "aime", "math", "humaneval", "mbpp", "arc",
    "hellaswag", "winogrande", "squad", "glue", "superglue", "imagenet",
    "cifar", "mnist", "coco", "bleu", "rouge",
})

_VERSIONED_RE = re.compile(
    r"(?<![\w-])(Flash[ -]Attention|Stable[ -]Diffusion|[A-Z][A-Za-z]{1,20})[ -]?"
    r"((?:[Vv]|[Rr])?\d+(?:\.\d+)?(?:[oOvV]|x\d+(?:\.\d+)?[Bb])?)"
    r"(?![\w]|\.\d|-(?:[Bb]it|[Ww]ay|[Hh]op|[Ss]tage|[Ll]ayer|[Hh]ead|[Tt]oken|[Ss]hot)\b)"
)
_OPENAI_O_RE = re.compile(
    r"(?<![\w-])OpenAI\s+(o\d+(?:-(?:mini|pro|preview|high))?)"
    r"(?:\s*(?:/|and|or)\s*(o\d+(?:-(?:mini|pro|preview|high))?))*"
    r"(?![\w-])"
)
_OPENAI_O_TOKEN_RE = re.compile(r"\bo\d+(?:-(?:mini|pro|preview|high))?\b")
_STANDALONE_O_VARIANT_RE = re.compile(
    r"(?<![\w-])(o\d+-(?:mini|pro|preview|high))(?![\w-])"
)
_YEAR_RE = re.compile(r"^(19|20)\d\d$")
# Unversioned names of external systems that are commonly asked about. Matching any of these only
# triggers a corpus lookup; it never refuses by itself.
EXTERNAL_SYSTEM_NAMES = (
    "ChatGPT", "Claude", "PaLM", "AlphaFold", "Mixtral", "Mistral", "Gemini", "Gemma", "Falcon",
    "BERT-Large", "BERT-Base", "BERT", "RoBERTa", "DeBERTa", "Grok", "Diffusion Transformer",
    "Switch Transformer", "DiT", "Stable Diffusion", "Copilot", "Mamba", "Jamba", "RWKV",
    "Command R", "Cohere", "DALL-E", "Sora", "Midjourney",
)
_EXTERNAL_RE = re.compile(
    r"(?<![\w-])("
    + "|".join(re.escape(n) for n in sorted(EXTERNAL_SYSTEM_NAMES, key=len, reverse=True))
    + r")(?![\w-])"
)


def normalize_phrase(text: str) -> str:
    t = text.lower().replace("\u2013", " ").replace("\u2014", " ")
    t = re.sub(r"[-_]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def extract_subject_names(question: str) -> List[str]:
    names: List[str] = []
    for m in _VERSIONED_RE.finditer(question):
        base, ver = m.group(1), m.group(2)
        if _YEAR_RE.match(ver) or base.lower() in _NON_MODEL_BASES:
            continue
        if re.fullmatch(r"flash[ -]attention", base, re.I):
            base = "FlashAttention"
        names.append(f"{base} {ver}")
    for m in _OPENAI_O_RE.finditer(question):
        for o_tok in _OPENAI_O_TOKEN_RE.findall(m.group(0)):
            names.append(f"OpenAI {o_tok}")
    for m in _STANDALONE_O_VARIANT_RE.finditer(question):
        tok = m.group(1)
        if f"OpenAI {tok}" not in names:
            names.append(tok)
    names += [m.group(1) for m in _EXTERNAL_RE.finditer(question)]
    return list(dict.fromkeys(names))


_IGNORED_ORG_OR_GENERIC: frozenset[str] = frozenset({
    "openai", "anthropic", "google", "deepmind", "meta", "bytedance", "alibaba",
    "moonshot", "nvidia", "microsoft", "amazon", "aws", "gcp", "deepseek",
    "transformer", "transformers", "llm", "llms", "language model", "language models",
})
_PARAM_SIZE_TAIL_RE = re.compile(r"\s+\d+(?:\.\d+)?[bmkt]$", re.I)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)?")


def unverified_mentioned_models(
    question: str,
    mentioned_models: Sequence[str],
    vector_store: Any,
    resolver: Any = None,
    graph_store: Any = None,
) -> List[str]:
    """Deterministic corpus check for LLM-extracted `mentioned_models`."""
    if not mentioned_models or vector_store is None or not hasattr(vector_store, "text_exists"):
        return []

    q_norm = normalize_phrase(question)
    q_tokens = set(_TOKEN_RE.findall(q_norm))

    def _is_in_graph(norm_key: str, raw_low: str) -> bool:
        if resolver is None or not hasattr(resolver, "alias_to_ids"):
            return False
        for key in (norm_key, raw_low):
            for eid in resolver.alias_to_ids.get(key, ()):
                if graph_store is None or graph_store.has_entity(eid):
                    return True
        return False

    missing: List[str] = []
    for raw in mentioned_models:
        name = str(raw or "").strip()
        if len(name) < 2:
            continue
        n_norm = normalize_phrase(name)
        if not n_norm or _YEAR_RE.match(n_norm) or n_norm in _IGNORED_ORG_OR_GENERIC:
            continue

        # Surface-grounding guard: skip inferred names not mentioned in the question.
        n_tokens = _TOKEN_RE.findall(n_norm)
        if n_norm not in q_norm and not (n_tokens and all(tok in q_tokens for tok in n_tokens)):
            continue

        raw_low = name.lower()
        if _is_in_graph(n_norm, raw_low) or vector_store.text_exists(n_norm):
            continue
        if _PARAM_SIZE_TAIL_RE.search(n_norm):
            base_norm = _PARAM_SIZE_TAIL_RE.sub("", n_norm).strip()
            if base_norm and (_is_in_graph(base_norm, base_norm) or vector_store.text_exists(base_norm)):
                continue
        missing.append(name)

    return list(dict.fromkeys(missing))


def unverified_subjects(question: str, vector_store: Any) -> List[str]:
    """Named subjects of the question that do not occur anywhere in the indexed corpus text."""
    names = extract_subject_names(question)
    if not names or vector_store is None or not hasattr(vector_store, "text_exists"):
        return []
    return [n for n in names if not vector_store.text_exists(normalize_phrase(n))]


def refusal_for(names: Iterable[str]) -> str:
    listed = ", ".join(names)
    return (f"The indexed corpus does not cover {listed}, so I can't answer this without guessing. "
            "It covers 2017-2026 LLM architecture papers such as the Transformer, LLaMA, DeepSeek-V2/V3/R1, "
            "GQA, RoPE, YaRN, DPO, Chinchilla and PagedAttention.")
