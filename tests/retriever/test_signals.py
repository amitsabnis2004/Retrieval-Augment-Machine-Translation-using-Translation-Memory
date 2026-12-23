import pytest

from src.retriever.signals import length_ratio, lexical_overlap, name_match, names, number_match


def test_lexical_overlap_is_jaccard_of_normalized_words():
    assert lexical_overlap("The farmers met.", "the farmers, left") == pytest.approx(2 / 4)


@pytest.mark.parametrize("a,b", [("", "farmers"), ("farmers", ""), ("", ""), ("...", "farmers")])
def test_lexical_overlap_empty(a, b):
    assert lexical_overlap(a, b) == 0.0


def test_number_match_share_of_distinct_query_numbers():
    assert number_match("5 of 10 and 5 more", "there were 5 boxes") == pytest.approx(0.5)


def test_number_match_without_query_numbers_is_one():
    assert number_match("no digits here", "7 days") == 1.0
    assert number_match("", "") == 1.0


def test_number_match_empty_candidate():
    assert number_match("7 days", "") == 0.0


@pytest.mark.parametrize("a,b", [("25,000 people", "25000 people"), ("25000", "Rs 25,000."),
                                 ("1,00,000 votes", "100000 votes")])
def test_same_number_in_another_form_matches(a, b):
    assert number_match(a, b) == 1.0


def test_number_inside_a_longer_number_does_not_match():
    assert number_match("25 people", "250 people") == 0.0
    assert number_match("2.5 km", "25 km") == 0.0


def test_names_in_a_sentence():
    assert names("Narendra Modi spoke in Delhi.") == {"narendra", "modi", "delhi"}


def test_sentence_initial_capital_alone_is_not_a_name():
    assert names("The farmers met.") == set()
    assert names("They left. Then it rained.") == set()


def test_i_is_never_a_name():
    assert names("Yesterday I went home, and I'm tired.") == set()


def test_possessive_and_title():
    assert names("We read Modi's speech to Dr. Rao.") == {"modi", "dr", "rao"}


@pytest.mark.parametrize("text", ["India Wins Final Match", "POLICE ARREST THREE MEN IN CITY"])
def test_headline_or_all_capitals_gives_no_names(text):
    assert names(text) == set()


def test_name_match_share_case_insensitive():
    assert name_match("We met Ravi in Delhi.", "RAVI went home") == pytest.approx(0.5)


def test_name_match_counts_a_sentence_initial_word_in_the_candidate():
    assert name_match("We met Ravi.", "Ravi left early.") == 1.0


def test_name_match_without_query_names_is_one():
    assert name_match("The farmers met.", "Delhi") == 1.0
    assert name_match("", "") == 1.0


def test_name_match_empty_candidate():
    assert name_match("We met Ravi.", "") == 0.0


def test_length_ratio():
    assert length_ratio("one two", "one two three four") == 0.5
    assert length_ratio("one two three four", "one two") == 0.5


@pytest.mark.parametrize("a,b", [("", "one"), ("one", ""), ("", "")])
def test_length_ratio_empty(a, b):
    assert length_ratio(a, b) == 0.0


def test_opening_article_is_not_a_name():
    from src.retriever.signals import names

    assert names("The Prime Minister spoke.") == {"prime", "minister"}
    assert names("In Delhi it rained.") == {"delhi"}
    assert names("The Hague hosted it.") == {"hague"}
