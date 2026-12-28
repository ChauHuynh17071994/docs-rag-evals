import pytest

from rag.conversation import RuleCondenser, get_condenser, is_follow_up

FIRST = "What is the daily allowance for trips abroad?"


@pytest.mark.parametrize(
    "question",
    ["And for domestic trips?", "What about hotels?", "Who approves it?", "Is that per night?", "Taxis?"],
)
def test_follow_ups_are_detected(question):
    assert is_follow_up(question)


@pytest.mark.parametrize(
    "question",
    [
        "How fast must a stolen laptop be reported?",
        "What is the minimum password length?",
        "Who approves a purchase of 20,000 euros?",
    ],
)
def test_standalone_questions_are_not_follow_ups(question):
    assert not is_follow_up(question)


def test_follow_up_carries_previous_terms():
    condensed = RuleCondenser().condense("And for domestic trips?", [FIRST])
    assert condensed.startswith("And for domestic trips?")
    assert "daily" in condensed and "allowance" in condensed
    # "trips" is already in the follow-up and is not repeated.
    assert condensed.count("trips") == 1


def test_standalone_question_is_unchanged():
    question = "How fast must a stolen laptop be reported?"
    assert RuleCondenser().condense(question, [FIRST]) == question


def test_no_history_is_unchanged():
    assert RuleCondenser().condense("And for domestic trips?", []) == "And for domestic trips?"


def test_only_the_last_turn_is_used_by_default():
    history = ["How many days of annual leave do I get?", FIRST]
    condensed = RuleCondenser().condense("What about hotels?", history)
    assert "allowance" in condensed and "leave" not in condensed


def test_get_condenser():
    assert get_condenser(None) is None
    assert get_condenser("none") is None
    assert get_condenser("rules").name == "rules"
    with pytest.raises(ValueError):
        get_condenser("bogus")
