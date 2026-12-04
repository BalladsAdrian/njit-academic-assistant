import pytest

from app.search import rrf_fuse


def test_chunk_found_by_both_searches_ranks_first():
    keyword = [1, 2, 3]
    vector = [9, 1, 8]
    fused = rrf_fuse([keyword, vector])
    assert fused[0][0] == 1


def test_all_candidates_from_both_lists_are_kept():
    fused = rrf_fuse([[1, 2], [3, 4]])
    assert {cid for cid, _ in fused} == {1, 2, 3, 4}


def test_higher_rank_gives_higher_score():
    fused = dict(rrf_fuse([[10, 20, 30]]))
    assert fused[10] > fused[20] > fused[30]


def test_score_formula():
    fused = dict(rrf_fuse([[5]], k=60))
    assert fused[5] == pytest.approx(1 / 61)


def test_empty_rankings():
    assert rrf_fuse([[], []]) == []


def test_ties_are_broken_deterministically():
    assert rrf_fuse([[2], [1]]) == rrf_fuse([[2], [1]])
