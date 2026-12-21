"""Reranker output validation and fallback (plan Phase 4; PREREGISTRATION Amendment 2, item 5)."""

import json

from src.rerank.reranker import ndcg10, parse

C = [11, 22, 33] + list(range(100, 117))  # 20 candidate movieIds


def out(ids, ranks=None):
    ranks = ranks or list(range(1, len(ids) + 1))
    return json.dumps([{"movie_id": i, "rank": r, "short_reason": "x"} for i, r in zip(ids, ranks, strict=True)])


def test_valid_output_sorted_by_rank():
    ids = list(reversed(C))
    ranked, status = parse(out(ids, list(range(20, 0, -1))), C)  # ranks say: original order
    assert status == "ok" and ranked == C


def test_strict_rule_falls_back_on_any_error():
    assert parse(out(C[:-1] + [999]), C, strict=True) == (None, "fallback_unknown_id")
    assert parse(out(C[:-1] + [C[0]]), C, strict=True) == (None, "fallback_duplicate_id")
    assert parse(out(C[:-1]), C, strict=True) == (None, "fallback_missing_id")
    assert parse("not json", C) == (None, "fallback_unparseable")


def test_tail_repair_amendment3():
    # repeat at the end, last candidate missing: keep order, append the missing one
    ranked, status = parse(out(C[:-1] + [C[3]]), C)
    assert status == "ok_tail_repaired" and ranked == C
    # missing candidates are appended in displayed order
    ranked, status = parse(out(C[:15] + [C[0]] * 5), C)
    assert status == "ok_tail_repaired" and ranked == C
    # a repeat inside the top 10 still falls back; unknown IDs always fall back
    assert parse(out(C[:5] + [C[0]] + C[6:]), C) == (None, "fallback_duplicate_in_top10")
    assert parse(out(C[:-1] + [999]), C) == (None, "fallback_unknown_id")


def test_bad_ranks_use_array_order():
    ranked, status = parse(out(C, [1] * 20), C)
    assert status == "ok_rank_repaired" and ranked == C


def test_ndcg10_by_hand():
    assert ndcg10([5, 6, 7], {5}) == 1.0
    assert abs(ndcg10([6, 5], {5}) - 1 / __import__("math").log2(3)) < 1e-12
