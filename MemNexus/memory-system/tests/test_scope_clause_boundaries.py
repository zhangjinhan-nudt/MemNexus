"""Local grammatical boundaries preserve facts without dropping their operators."""
import pytest

from agent_memory.evidence_policy import assertion_supported, question_only, source_assertion_spans


@pytest.mark.parametrize('source, quote', [
    ("Mira: I have no events booked, but I'm hoping to visit a museum next month.", "I'm hoping to visit a museum next month"),
    ("No news yet - I adopted a cat last week.", "I adopted a cat last week"),
    ("The trip was not easy, my friend had an accident on Sunday.", "my friend had an accident on Sunday"),
    ("Though I didn't win, I received a small award.", "I received a small award"),
    ("Mira: Even though they cannot speak, our time together is valuable.", "our time together is valuable"),
    ("I received the parcel, but if it breaks I will request a replacement.", "I received the parcel"),
    ("That picture reminds me of home and how much I miss the lake.", "how much I miss the lake"),
    ("When I turned ten, dad signed me up for a team.", "When I turned ten, dad signed me up for a team"),
    ("Was very nervous when I presented my work.", "Was very nervous when I presented my work"),
    ("Can you recommend an activity like the tour, which took me two hours?", "the tour, which took me two hours"),
    ("Mira: [Image: a sketch] It's not easy, my colleague had an accident yesterday.", "my colleague had an accident yesterday"),
    ("I organized a concert, which was a success and raised money for the school.", "raised money for the school"),
    ("I own a poster, which is one of 500 copies, alongside the clock.", "one of 500 copies"),
    ("The aquarium, which currently has ten fish, sits by the wall.", "currently has ten fish"),
    ("Mira: When setbacks come my way, I remind myself of my goals.", "I remind myself of my goals"),
    ("That's why I like your suggestions, I usually enjoy them more than if I chose randomly.", "That's why I like your suggestions"),
])
def test_explicit_independent_statement_keeps_its_local_scope(source, quote):
    assert assertion_supported(source, quote)


@pytest.mark.parametrize('source, quote', [
    ("Mira: I did not receive the parcel, but I ordered it.", "receive the parcel"),
    ("If I win - I will buy a bicycle.", "I will buy a bicycle"),
    ("If I win, I will buy a bicycle.", "I will buy a bicycle"),
    ("I will buy a bicycle if I win.", "I will buy a bicycle"),
    ("I would buy a bicycle, and if I won I would ride it.", "I would ride it"),
    ("Although I did not attend, I watched the recording.", "attend"),
    ("Can you recommend a route, which routes are safe?", "routes are safe"),
    ("Can you recommend a route, which did not take two hours?", "take two hours"),
    ("Can you recommend a route, which I might take if it is safe?", "which I might take"),
    ("I never bought a bicycle, a blue one with a basket.", "a blue one with a basket"),
    ("I don't know whether the package arrived - it may be delayed.", "the package arrived"),
])
def test_independent_boundary_does_not_erase_true_conditions_or_negation(source, quote):
    assert not assertion_supported(source, quote)


@pytest.mark.parametrize('source', [
    "Was I nervous yesterday", "Was Mira nervous yesterday", "Was the speaker nervous yesterday",
    "Do shops close early", "Can children enter the venue", "Is enough water available",
    "Was very little water available?", "Mira: Did I receive the parcel?",
])
def test_questions_remain_questions_without_relying_only_on_terminal_punctuation(source):
    assert question_only(source)


def test_negating_ownership_does_not_negate_a_separate_usage_statement():
    # A shared/rented car can be driven without being owned or bought. These
    # source quotes establish the stated usage, not an inferred ownership fact.
    text = "I don't own the car, which I drive every day."
    assert assertion_supported(text, "which I drive every day")
    assert not assertion_supported(text, "own the car")


def test_relative_clause_keeps_its_own_negation_and_external_condition():
    text = "I didn't buy the car, which I don't drive daily."
    assert not assertion_supported(text, "drive daily")
    assert assertion_supported(text, "which I don't drive daily")
    conditional = "If I owned the car, which I would drive daily, I would visit."
    assert not assertion_supported(conditional, "which I would drive daily")


@pytest.mark.parametrize('source', [
    "The opening time is not 8 AM but 11 AM.",
    "Correction: The opening time was not 8 AM, but 11 AM.",
    "The opening time was not 8 am, but 11 am.",
    "The duration was not 8 hours, but 11 hours.",
])
def test_numeric_alternative_preserves_shared_correction_predicate(source):
    assert [source[left:right] for left, right in source_assertion_spans(source)] == [source]


def test_real_subject_and_auxiliary_still_form_independent_clause():
    source = "The shop was not open, but I am here now."
    assert assertion_supported(source, "I am here now")
    assert not assertion_supported(source, "open")
