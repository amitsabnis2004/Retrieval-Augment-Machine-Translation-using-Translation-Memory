from src.data.text import clean_quotes, normalize, pair_id, reject_reason


def test_normalize():
    assert normalize("  Hello,   WORLD! ") == "hello world"


def test_reject_empty():
    assert reject_reason("", "ಮಳೆ") == "empty"
    assert reject_reason("Rain", "   ") == "empty"


def test_reject_wrong_script():
    assert reject_reason("Rain", "बारिश") == "wrong_script"
    assert reject_reason("ಮಳೆ", "ಮಳೆ") == "wrong_script"


def test_reject_length_ratio():
    assert reject_reason("It is raining heavily in Bengaluru today.", "ಮಳೆ") == "length_ratio"


def test_accept():
    assert reject_reason("It rained.", "ಮಳೆ ಬಂತು.") is None


def test_clean_quotes():
    assert clean_quotes('"""Amused yet again."') == '"Amused yet again."'
    out = clean_quotes('""" ಪಾಲ್ ಬಾನ್."')
    assert out == '" ಪಾಲ್ ಬಾನ್."'
    assert '""' not in out
    assert clean_quotes('He said "yes".') == 'He said "yes".'
    assert clean_quotes('"Hello there.') == "Hello there."
    assert clean_quotes('Hello there."') == "Hello there."


def test_reject_quote_mismatch():
    assert reject_reason('He said "yes".', "ಅವನು ಹೌದು ಎಂದನು.") == "quote_mismatch"
    assert reject_reason('He said "yes".', 'ಅವನು "ಹೌದು" ಎಂದನು.') is None


def test_pair_id_normalized():
    assert pair_id("Hello, world") == pair_id("hello world")
    assert pair_id("Hello, world") != pair_id("Hello, there")


def test_clean_text_stores_nfc():
    from src.data.text import clean_text

    two_part, one_char = "\u0c95\u0cc6\u0cc2", "\u0c95\u0cca"  # the same syllable, "ko"
    assert clean_text(two_part) == one_char
    assert clean_text(f'"""{two_part}"""') == f'"{one_char}"'  # quotes are still repaired
    assert clean_text(one_char) == one_char
    assert pair_id(f"x {two_part}") == pair_id(f"x {one_char}")  # so IDs do not change
