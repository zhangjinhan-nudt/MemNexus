"""Background facts keep their own scope inside direct and indirect inquiries."""
import pytest

from agent_memory.evidence_policy import assertion_supported, source_assertion_scopes


@pytest.mark.parametrize("lead", [
    "I wonder if", "I was wondering if", "We asked whether", "They are asking if",
])
@pytest.mark.parametrize("punctuation", [".", "?"])
def test_independent_relative_fact_survives_indirect_inquiry(lead, punctuation):
    source = f"{lead} I should repair my bicycle, which I bought in April{punctuation}"
    assert assertion_supported(source, "my bicycle, which I bought in April")
    assert not assertion_supported(source, "I should repair my bicycle")


@pytest.mark.parametrize("source,quote", [
    ("I'm also wondering if I should repot my snake plant, which I got from my sister last month.",
     "my snake plant, which I got from my sister last month"),
    ("I was wondering if you could help with content, since my video has 1,456 views.",
     "my video has 1,456 views"),
    ("Can you suggest an itinerary, since we visited the museum yesterday?",
     "we visited the museum yesterday"),
    ("I wonder whether I should repair the sensor, because the circuit has stopped working.",
     "the circuit has stopped working"),
])
def test_separate_background_assertion(source, quote):
    assert assertion_supported(source, quote)


@pytest.mark.parametrize("source,quote", [
    ("If I bought a bicycle, which I could use for commuting, I would cycle.",
     "which I could use for commuting"),
    ("I wonder if I should repair my bicycle if it breaks, which I would do tomorrow.",
     "which I would do tomorrow"),
    ("I wonder if I should repair the sensor, since the circuit might stop if power fails.",
     "the circuit might stop"),
    ("Can you help, since did I buy a bicycle?", "I buy a bicycle"),
    ("I wonder whether I bought a bicycle.", "I bought a bicycle"),
    ("I asked if Emily lives in Denver.", "Emily lives in Denver"),
    ("Could you tell me whether I bought a bicycle?", "I bought a bicycle"),
    ("I will repair my bicycle if it breaks, since I would need it.", "I would need it"),
    ("Unless I own a bicycle, which I would ride daily, I will walk.", "which I would ride daily"),
    ("I wonder if I should repair my bicycle, which I did not buy in April.", "buy in April"),
    ("I wonder if I should repair my bicycle, which I might buy if I get paid.", "which I might buy"),
])
def test_background_does_not_erase_real_condition_or_promote_question(source, quote):
    assert not assertion_supported(source, quote)


def test_background_negation_is_preserved_locally():
    source = "I wonder if I should recycle my radio, since it does not work."
    assert assertion_supported(source, "it does not work")
    assert not assertion_supported(source, "work")
    scopes = source_assertion_scopes(source)
    assert any(source[s['start']:s['end']] == "it does not work" for s in scopes)


def test_relative_subject_without_explicit_predicate_parse_is_not_broadly_promoted():
    source = "Can you suggest a game, which games are cheap?"
    assert not assertion_supported(source, "games are cheap")
