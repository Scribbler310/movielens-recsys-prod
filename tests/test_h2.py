"""H2 condition construction and Holm correction (PREREGISTRATION H2, Amendment 2)."""

from types import SimpleNamespace

from src.rerank.h2_deference import TRUE_SCORES, build, holm


def test_true_scores_are_100_down_to_5():
    assert TRUE_SCORES[0] == 100 and TRUE_SCORES[-1] == 5 and len(TRUE_SCORES) == 20


def test_conditions():
    r = SimpleNamespace(cands=list(range(500, 520)))
    c = build(7, r, None)
    assert c["C2"] == (list(range(500, 520)), None)  # retriever order, no scores
    assert c["C1"][0] == c["C3"][0] == c["C4"][0]  # same shuffle in C1, C3, C4
    assert sorted(c["C1"][0]) == list(range(500, 520)) and c["C1"][0] != list(range(500, 520))
    shown3 = dict(zip(*c["C3"], strict=True))
    assert shown3[500] == 100 and shown3[519] == 5  # true score follows retriever rank
    shown4 = dict(zip(*c["C4"], strict=True))
    assert sorted(shown4.values()) == sorted(TRUE_SCORES) and shown4 != shown3  # same values, reassigned
    assert build(7, r, None) == c  # deterministic per query


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adj == {"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5}
