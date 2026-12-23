import pytest
from IndicTransToolkit import IndicProcessor

from src.models.context import ContextBuilder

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
    built, _ = builder.build("Call 98765-43210 now.", [EXAMPLE])
    maps = queued(builder)
    assert len(maps) == 1
    assert set(maps[0].values()) == {"98765-43210"}
    assert "2500" in built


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
