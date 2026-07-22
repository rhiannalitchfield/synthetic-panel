"""Response parsing tiers."""

import pytest

from synthetic_panel.models import ParseStatus, Question
from synthetic_panel.parse import normalize, parse_choice


Q = Question(id="q1", text="How do you feel?",
             options=["Strongly agree", "Agree", "Disagree", "Don't know"])

YESNO = Question(id="q2", text="Yes?", options=["Yes", "No"])


def test_clean_answer_format():
    choice, status = parse_choice("ANSWER: Agree", Q)
    assert (choice, status) == ("Agree", ParseStatus.OK)


def test_answer_format_is_case_insensitive():
    choice, status = parse_choice("answer: agree", Q)
    assert (choice, status) == ("Agree", ParseStatus.OK)


def test_answer_with_trailing_punctuation():
    choice, status = parse_choice("ANSWER: Agree.", Q)
    assert (choice, status) == ("Agree", ParseStatus.OK)


def test_bare_option_without_prefix():
    choice, status = parse_choice("Disagree", Q)
    assert (choice, status) == ("Disagree", ParseStatus.OK)


def test_apostrophe_option_matches():
    choice, status = parse_choice("ANSWER: Dont know", Q)
    assert (choice, status) == ("Don't know", ParseStatus.OK)


def test_answer_buried_in_prose_is_recovered():
    choice, status = parse_choice(
        "Honestly, given how things have gone, I would have to say I disagree.",
        Q,
    )
    assert (choice, status) == ("Disagree", ParseStatus.RECOVERED)


def test_longest_nested_option_wins():
    # "Agree" is a substring of "Strongly agree"; the specific one should win.
    choice, status = parse_choice("ANSWER: Strongly agree", Q)
    assert choice == "Strongly agree"
    assert status == ParseStatus.OK

    choice, status = parse_choice("I strongly agree with this", Q)
    assert (choice, status) == ("Strongly agree", ParseStatus.RECOVERED)


def test_genuinely_ambiguous_response_is_unparseable():
    # Both options appear and neither contains the other.
    choice, status = parse_choice("Could be Agree, could be Disagree", Q)
    assert choice is None
    assert status == ParseStatus.UNPARSEABLE


def test_letter_label_is_recovered():
    choice, status = parse_choice("ANSWER: B", Q)
    assert (choice, status) == ("Agree", ParseStatus.RECOVERED)


def test_number_label_is_recovered():
    choice, status = parse_choice("3", Q)
    assert (choice, status) == ("Disagree", ParseStatus.RECOVERED)


def test_option_word_prefix_label():
    choice, status = parse_choice("option 1", Q)
    assert (choice, status) == ("Strongly agree", ParseStatus.RECOVERED)


def test_number_inside_prose_is_not_a_label():
    # "3" here is not an answer selection, and there is no matching option.
    choice, status = parse_choice("I'd rate it 3 out of 10 honestly", Q)
    assert choice is None
    assert status == ParseStatus.UNPARSEABLE


def test_out_of_range_label_is_not_matched():
    choice, status = parse_choice("ANSWER: 9", Q)
    assert choice is None


def test_answer_then_rambling_takes_the_first_line():
    choice, status = parse_choice(
        "ANSWER: Agree\nAlthough honestly I go back and forth on this.", Q
    )
    assert (choice, status) == ("Agree", ParseStatus.OK)


def test_empty_response_is_unparseable():
    for text in ("", "   ", "\n\n"):
        choice, status = parse_choice(text, Q)
        assert choice is None
        assert status == ParseStatus.UNPARSEABLE


def test_refusal_is_unparseable_not_guessed():
    choice, status = parse_choice(
        "I'm not comfortable roleplaying as a specific demographic.", YESNO
    )
    assert choice is None
    assert status == ParseStatus.UNPARSEABLE


def test_normalize_strips_case_and_punctuation():
    assert normalize("  Don't   KNOW! ") == "dont know"
