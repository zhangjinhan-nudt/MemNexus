"""Wrong temporal arity can be repaired by choosing the correct existing clock."""
import asyncio
from copy import deepcopy
from datetime import UTC, datetime

import pytest

from agent_memory.models import Hit, QueryPlan
from agent_memory.providers import CallableModel
from agent_memory.synthesis import AnswerTable, render_table, validate_table, validation_feedback


def source(text):
    return Hit(content=text, score=1, source_file="fixture", chunk_id="inspection", metadata={
        "source_events": [{"text": text, "role": "user", "speaker": "user",
                           "occurred_at": "2035-03-01T12:00:00+00:00", "evidence_grade": "primary",
                           "context_only": False, "time_derivations": []}]})


def answer(text, *, operation="time_difference", count=1, unit="days"):
    inputs = [{"identity": f"inspection {i}", "statement": "The recorded inspection ended.",
               "supports": [{"source_id": 1, "quote": text}],
               "time_ref": {"source_id": 1, "source_event": 1, "reference": 1}}
              for i in range(count)]
    return AnswerTable.model_validate({"slots": [{"target": "Report the requested interval.",
        "derivation": "Use the selected event and the appropriate endpoint.",
        "values": [{"basis": "inference", "operation": operation, "unit": unit, "inputs": inputs}]}]})


@pytest.mark.parametrize("unit,clock,expected", [
    ("days", datetime(2035, 3, 22, tzinfo=UTC), "21 days ago"),
    ("months", datetime(2035, 5, 1, tzinfo=UTC), "2 months ago"),
])
def test_one_existing_repair_can_select_since_instead_of_fabricating_an_endpoint(unit, clock, expected):
    text = "The equipment inspection ended on 2035-03-01."
    sources = [source(text)]
    initial = answer(text, unit=unit)
    repaired = deepcopy(initial)
    repaired.slots[0].values[0].operation = "time_since"
    calls = []

    async def chat(prompt):
        calls.append(prompt)
        return initial.model_dump_json() if len(calls) == 1 else repaired.model_dump_json()

    result = asyncio.run(CallableModel(chat).synthesize(initial.slots[0].target, QueryPlan(), sources,
                                                      as_of=clock))
    assert render_table(result) == expected
    assert len(calls) == 2
    assert "Reassess the selected operation before changing the input count" in calls[1]
    assert "time_difference compares two source-event times" in calls[1]
    assert "time_since compares one source-event time with the supplied as_of question clock" in calls[1]
    assert "Do not add or copy a source time_ref" in calls[1]
    assert initial.slots[0].values[0].operation == "time_difference"


@pytest.mark.parametrize("as_of,wording", [
    ("2035-03-22", "The as_of question clock is supplied"),
    (None, "No as_of question clock is supplied"),
])
@pytest.mark.parametrize("operation,count", [
    ("time_difference", 1), ("time_since", 2), ("time_earlier", 1), ("time_compare", 3),
])
def test_invalid_arity_feedback_describes_choices_without_rewriting_inputs(operation, count, as_of, wording):
    text = "The equipment inspection ended on 2035-03-01."
    result = answer(text, operation=operation, count=count)
    before = result.model_dump()
    with pytest.raises(ValueError) as caught:
        validate_table(result, [source(text)], [result.slots[0].target], "duration", as_of=as_of)
    assert wording in str(caught.value)
    assert "Reassess the selected operation" in str(caught.value)
    assert result.model_dump() == before


def test_repair_names_independent_reference_and_arity_failures():
    text = "The equipment inspection ended on 2035-03-01."
    table = answer(text, count=1)
    table.slots[0].values[0].inputs[0].time_ref = None
    before = table.model_dump()
    sources = [source(text)]
    with pytest.raises(ValueError) as caught:
        validate_table(table, sources, [table.slots[0].target], "duration", as_of="2035-03-22")
    feedback = validation_feedback(table, caught.value, sources=sources, as_of="2035-03-22")
    assert "exactly two selected inputs" in feedback
    assert "input 1: Each temporal input needs an explicit time_ref" in feedback
    assert table.model_dump() == before


def test_recommendation_feedback_identifies_an_asserted_clause_in_a_mixed_user_turn():
    from agent_memory.synthesis import _recommendation_user_assertion_error
    question = source("Should I take up climbing?")
    mixed = source("I have a sprained ankle. Which exercises could I try?")
    mixed.metadata["source_events"][0]["evidence_grade"] = "secondary"
    feedback = _recommendation_user_assertion_error([question, mixed])
    assert "eligible user assertions: 2." in feedback
    assert "sprained ankle" in feedback
    assert "Which exercises" not in feedback
