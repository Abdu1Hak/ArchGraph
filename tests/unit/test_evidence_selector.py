"""CoverageSelector: parsing, budget handling, fill-by-prior-order and fallback (no network)."""
import json

import pytest

from src.retrieval.evidence_selector import CoverageSelector


class _Fake(CoverageSelector):
    def __init__(self, reply, **kw):
        super().__init__(client=object(), **kw)
        self.reply, self.calls, self.last_input = reply, 0, ""

    def _call(self, user_input):
        self.calls += 1
        self.last_input = user_input
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


PASSAGES = [f"passage {i}" for i in range(12)]


def test_model_picks_come_first_then_prior_order_fills():
    sel = _Fake(json.dumps({"needs": ["a", "b"], "selected": [9, 4]}))
    idx, trace = sel.select("q", PASSAGES, k=4)
    assert idx == [9, 4, 0, 1]
    assert trace["needs"] == ["a", "b"] and trace["model_picked"] == 2 and not trace["fallback"]


def test_invalid_and_duplicate_indices_are_dropped_and_k_is_respected():
    sel = _Fake(json.dumps({"needs": [], "selected": [3, 3, 99, -1, "x", 5, 6, 7, 8]}))
    idx, _ = sel.select("q", PASSAGES, k=3)
    assert idx == [3, 5, 6]


def test_malformed_reply_falls_back_to_prior_order():
    idx, trace = _Fake("not json").select("q", PASSAGES, k=4)
    assert idx == [0, 1, 2, 3] and trace["fallback"] is True


def test_quota_or_transport_errors_are_not_swallowed():
    with pytest.raises(RuntimeError):
        _Fake(RuntimeError("daily quota exhausted")).select("q", PASSAGES, k=4)


def test_small_pool_skips_the_model_call():
    sel = _Fake("{}")
    idx, trace = sel.select("q", PASSAGES[:3], k=6)
    assert idx == [0, 1, 2] and sel.calls == 0 and trace["used_model"] is False


def test_pool_is_capped_and_k_is_bounded_by_max_k():
    sel = _Fake(json.dumps({"needs": [], "selected": []}), max_candidates=5, max_k=4)
    idx, trace = sel.select("q", PASSAGES, k=9)
    assert trace["pool"] == 5 and trace["k"] == 4 and idx == [0, 1, 2, 3]
    assert "[5]" not in sel.last_input            # passages beyond the cap are never sent


def test_hints_and_truncation_appear_in_the_prompt():
    sel = _Fake(json.dumps({"selected": [1]}), max_passage_chars=100)
    sel.select("What links A and B?", ["x" * 500, "y"] * 4, k=2, hints=["A extends B"])
    assert "GRAPH HINTS" in sel.last_input and "A extends B" in sel.last_input
    assert "x" * 101 not in sel.last_input
