from intervals import merge_intervals


def test_contained_interval_does_not_shrink_the_merge():
    assert merge_intervals([[1, 10], [2, 3]]) == [[1, 10]]


def test_overlaps_merge_and_gaps_stay():
    assert merge_intervals([[1, 5], [2, 4], [6, 8]]) == [[1, 5], [6, 8]]
