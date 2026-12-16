from wordfreq import top_k


def test_tie_for_second_place_goes_to_first_alphabetically():
    assert top_k("the cat and the hat", 2) == [["the", 2], ["and", 1]]


def test_ties_at_the_top_are_alphabetical():
    assert top_k("b a c b a", 3) == [["a", 2], ["b", 2], ["c", 1]]
