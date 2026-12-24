import pytest
from IndicTransToolkit import IndicProcessor

from src.models.context import ContextBuilder, restore_forms

PREFIX = "eng_Latn kan_Knda "


class WordTokenizer:
    """One token per whitespace-separated word."""

    def __call__(self, text, truncation=False):
        return {"input_ids": text.split()}


def match(en, kn):
    return {"source_text": en, "target_text": kn}


def make_builder(max_len=256):
    return ContextBuilder(WordTokenizer(), IndicProcessor(inference=True),
                          IndicProcessor(inference=False), max_len)


def untuned_input(text):
    return IndicProcessor(inference=True).preprocess_batch([text], "eng_Latn", "kan_Knda")[0]


def queued(builder):
    return list(builder.processor._placeholder_entity_maps.queue)


EXAMPLE = match("The price is 2500 rupees.", "ಬೆಲೆ 2500 ರೂಪಾಯಿ.")


def test_no_matches_gives_the_untuned_input():
    text = "Pay 1234567 rupees before 10:30 on 12/05/2024."
    assert make_builder().build(text, []) == (untuned_input(text), [])


def test_one_example_gives_the_constrained_format_in_native_script():
    built, used = make_builder().build("The cost is high.", [EXAMPLE])
    assert built == (PREFIX + "The price is 2500 rupees . ### ಬೆಲೆ 2500 ರೂಪಾಯಿ . ### "
                     "The cost is high .")
    assert used == [EXAMPLE]


def test_numbers_in_the_example_do_not_enter_the_placeholder_map():
    builder = make_builder()
    dated = match("It was due on 12/05/2024.", "12/05/2024 ರಂದು.")
    built, _ = builder.build("Call me now.", [dated])
    assert queued(builder) == [{}]
    assert "ID1" not in built and built.count("2024") == 2


@pytest.mark.parametrize("text", ["Call 98765-43210 now.", "Come on 12/05/2024.",
                                  "Write to help@example.com.", "See https://www.example.com/a."])
def test_a_sentence_with_a_placeholder_uses_no_example(text):
    builder = make_builder()
    assert builder.has_placeholder(text)
    assert queued(builder) == []
    assert builder.build(text, [EXAMPLE]) == (untuned_input(text), [])


def test_short_numbers_need_no_placeholder():
    assert not make_builder().has_placeholder("He bought 250 books in 1962.")
    assert make_builder().build("He bought 250 books in 1962.", [EXAMPLE])[1] == [EXAMPLE]


@pytest.mark.parametrize("written", ["< ऐ. डि. 1 >", "< ऐडि1 >", "< ID1 >", "' ऐ. डि. 1 '", "ID1",
                                     "< ऐ. डि. १ >"])
def test_every_known_way_of_writing_a_placeholder_is_recognised(written):
    fixed = restore_forms(f"दर {written} आगिदॆ", {"<ID1>": "1,25,000"})
    assert "<ID1>" in fixed and "ऐ" not in fixed and "१" not in fixed
    assert fixed.startswith("दर ") and fixed.endswith(" आगिदॆ")


@pytest.mark.parametrize("text, numbers", [("< ऐ. डि. 2 >  x", {"<ID1>": "10:30"}),
                                           ("PAID 1  x", {"<ID1>": "10:30"}),
                                           ("< ऐ. डि. 1 >  x", {})])
def test_other_text_is_left_exactly_as_it_is(text, numbers):
    assert restore_forms(text, numbers) == text


def test_each_build_queues_exactly_one_map():
    builder = make_builder()
    builder.build("Gate 12:34 is open.", [])
    builder.build("Gate 56:78 is open.", [EXAMPLE])
    assert [set(m.values()) for m in queued(builder)] == [{"56:78"}]


def test_an_example_that_does_not_fit_is_absent():
    text = "The cost is high."
    built, used = make_builder(max_len=10).build(text, [EXAMPLE])
    assert (built, used) == (untuned_input(text), [])


def test_an_example_at_exactly_the_limit_is_kept():
    built, _ = make_builder().build("The cost is high.", [EXAMPLE])
    length = len(built.split())
    assert make_builder(max_len=length).build("The cost is high.", [EXAMPLE])[1] == [EXAMPLE]
    assert make_builder(max_len=length - 1).build("The cost is high.", [EXAMPLE])[1] == []


def test_a_too_long_match_is_skipped_and_the_next_tried():
    long = match("word " * 40, "ಪದ " * 40)
    built, used = make_builder(max_len=30).build("The cost is high.", [long, EXAMPLE])
    assert used == [EXAMPLE]
    assert "word" not in built


def test_several_fitting_matches_keep_their_order():
    other = match("It is cold.", "ಚಳಿ ಇದೆ.")
    built, used = make_builder().build("The cost is high.", [EXAMPLE, other])
    assert used == [EXAMPLE, other]
    assert built.count("###") == 4
    assert built.index("2500") < built.index("cold")
    assert built.endswith("### The cost is high .")


def test_a_query_with_the_separator_uses_no_example():
    text = "Press ### to continue."
    assert make_builder().build(text, [EXAMPLE]) == (untuned_input(text), [])


@pytest.mark.parametrize("bad", [match("Press ### now.", "ಈಗ ಒತ್ತಿ."),
                                 match("Press now.", "ಈಗ ### ಒತ್ತಿ."),
                                 match("", "ಈಗ."), match("Now.", "  ")])
def test_an_ambiguous_or_empty_example_does_not_fit(bad):
    text = "The cost is high."
    assert make_builder().build(text, [bad]) == (untuned_input(text), [])


def test_an_example_whose_digit_the_toolkit_loses_is_not_used():
    lost = match("Add these 6: salt and rice.", "ಈ 6: ಉಪ್ಪು ಮತ್ತು ಅಕ್ಕಿ.")
    text = "The cost is high."
    assert make_builder().build(text, [lost]) == (untuned_input(text), [])
    assert make_builder().build(text, [lost, EXAMPLE])[1] == [EXAMPLE]
