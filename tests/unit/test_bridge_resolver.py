"""BridgeResolver: parsing, the 'complete' short-circuit, fallback and prompt contents (no network)."""
import json

import pytest

from src.retrieval.bridge_resolver import BridgeResolver


class _Fake(BridgeResolver):
    def __init__(self, reply, **kw):
        super().__init__(client=object(), **kw)
        self.reply, self.calls, self.last_input = reply, 0, ""

    def _call(self, user_input):
        self.calls += 1
        self.last_input = user_input
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_incomplete_evidence_returns_the_queries_capped():
    r = _Fake(json.dumps({"complete": False, "missing": "the DeepSeek comparison", "queries": ["Chatbot Arena DeepSeek", "v3.2-exp terminus", "third"]}))
    q, trace = r.resolve("question", ["p0", "p1"], ["Chatbot Arena"])
    assert q == ["Chatbot Arena DeepSeek", "v3.2-exp terminus"]
    assert trace["complete"] is False and trace["missing"] == "the DeepSeek comparison" and not trace["fallback"]


def test_complete_evidence_means_no_second_pass_even_if_queries_given():
    q, trace = _Fake(json.dumps({"complete": True, "queries": ["x"]})).resolve("question", ["p0"])
    assert q == [] and trace["complete"] is True


def test_malformed_reply_means_no_second_pass():
    q, trace = _Fake("not json").resolve("question", ["p0"])
    assert q == [] and trace["fallback"] is True


def test_quota_or_transport_errors_propagate():
    with pytest.raises(RuntimeError):
        _Fake(RuntimeError("daily quota exhausted")).resolve("question", ["p0"])


def test_prompt_contains_question_entities_and_truncated_passages_only_up_to_the_cap():
    r = _Fake(json.dumps({"complete": True}), max_passages=2, max_passage_chars=100)
    r.resolve("What links A and B?", ["x" * 400, "second", "third"], ["Chatbot Arena", "Gemma 3"])
    assert "What links A and B?" in r.last_input and "Chatbot Arena" in r.last_input
    assert "[1] second" in r.last_input and "[2]" not in r.last_input and "x" * 101 not in r.last_input


def test_blank_queries_are_dropped():
    q, _ = _Fake(json.dumps({"complete": False, "queries": ["  ", "real query"]})).resolve("question", ["p"])
    assert q == ["real query"]
