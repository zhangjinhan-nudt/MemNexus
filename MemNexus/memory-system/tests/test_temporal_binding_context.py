"""Calendar binding repairs preserve event selection and use the existing call."""
import asyncio
from copy import deepcopy
from datetime import UTC, datetime

import pytest

from agent_memory.models import QueryPlan
from agent_memory.providers import CallableModel
from agent_memory.synthesis import AnswerTable, validate_table, render_table
from test_bound_temporal_operations import source, operand, table, execute


@pytest.mark.parametrize("text,quote", [
    ("The inspection finished after the routine checks today.", "The inspection finished"),
    ("Today the inspection finished after the routine checks.", "the inspection finished"),
    ("The package arrived with the courier on 2030-06-01.", "The package arrived"),
])
def test_missing_time_in_quote_is_localized_without_automatic_completion(text, quote):
    sources = [source(text)]
    answer = table(sources, operation="time_since", inputs=[operand(sources, 1, "event", quote=quote)])
    original = answer.model_dump()
    with pytest.raises(ValueError, match="Selected time expression:") as caught:
        execute(answer, sources, as_of="2030-06-04")
    assert "source 1, source_event 1, reference 1" in str(caught.value)
    assert "The time mention exists" in str(caught.value)
    assert answer.model_dump() == original


@pytest.mark.parametrize("text,quote,reference", [
    ("The first inspection ended today. The package arrived.", "The package arrived", 1),
    ("The first inspection ended today, and the package arrived.", "the package arrived", 1),
    ("The package was ordered yesterday and arrived today.", "arrived today", 1),
    ("The package was ordered yesterday and arrived today.", "The package", 2),
    ("If the package arrived today, I would be relieved.", "the package arrived", 1),
    ("The package did not arrive today.", "arrive", 1),
    ("The package arrived today. The package arrived yesterday.", "The package arrived", 1),
    ("Did the package arrive today?", "the package arrive", 1),
    ("I ordered the book, which arrived on May 3, 2023.", "I ordered the book", 1),
    ("I went to London after John returned on May 3, 2023.", "I went to London", 1),
    ("I bought a computer because my laptop broke on May 3, 2023.", "I bought a computer", 1),
])
def test_no_completion_across_scope_ambiguity_or_missing_operator(text, quote, reference):
    sources = [source(text)]
    answer = table(sources, operation="time_since", inputs=[operand(sources, 1, "event", quote=quote, reference=reference)])
    with pytest.raises(ValueError):
        execute(answer, sources, as_of="2030-06-04")
    assert answer.slots[0].values[0].inputs[0].supports[0].quote == quote


def scalar_case():
    sources = [source("I processed a batch last year, but it took 12 minutes.", context_only=False),
               source("The new processing took 7 minutes.", context_only=False)]
    inputs = [operand(sources, 1, "old processing", quote="it took 12 minutes"),
              operand(sources, 2, "new processing", quote="The new processing took 7 minutes")]
    inputs[0]['amount'], inputs[1]['amount'] = '12', '7'
    inputs[1].pop('time_ref')
    answer = table(sources, unit="minutes", value="5 minutes faster", inputs=inputs)
    return sources, answer


def test_scalar_duration_keeps_real_temporal_binding_error():
    sources, answer = scalar_case()
    before = answer.model_dump()
    with pytest.raises(ValueError, match="Invalid temporal binding") as caught:
        execute(answer, sources)
    assert "source-event/time-reference addresses" in str(caught.value)
    assert "Do not keep an unexecuted comparison" in str(caught.value)
    assert answer.model_dump() == before


def test_existing_one_repair_can_keep_sourced_scalar_reasoning():
    sources, initial = scalar_case()
    repaired = deepcopy(initial)
    repaired.slots[0].values[0].operation = "none"
    for item in repaired.slots[0].values[0].inputs:
        item.time_ref = None
    calls = []

    async def chat(prompt):
        calls.append(prompt)
        return initial.model_dump_json() if len(calls) == 1 else repaired.model_dump_json()

    result = asyncio.run(CallableModel(chat).synthesize(initial.slots[0].target, QueryPlan(), sources))
    assert render_table(result) == "5 minutes faster"
    assert len(calls) == 2
    assert "Invalid temporal binding" in calls[1]
    assert result.slots[0].values[0].operation == "none"


def test_existing_repair_can_cite_full_event_time_context():
    text = "The package arrived with the courier today."
    sources = [source(text, context_only=False)]
    initial = table(sources, operation="time_since", inputs=[operand(sources, 1, "arrival", quote="The package arrived")])
    repaired = deepcopy(initial)
    repaired.slots[0].values[0].inputs[0].supports[0].quote = text
    calls = []

    async def chat(prompt):
        calls.append(prompt)
        return initial.model_dump_json() if len(calls) == 1 else repaired.model_dump_json()

    result = asyncio.run(CallableModel(chat).synthesize(initial.slots[0].target, QueryPlan(), sources,
                        as_of=datetime(2030, 6, 4, tzinfo=UTC)))
    assert render_table(result) == "3 days ago"
    assert len(calls) == 2
    assert "Selected time expression: 'today'" in calls[1]
    assert "date is missing" in calls[1]


def test_unsupported_subday_unit_does_not_newly_reject_old_ordinary_inference():
    sources = [source("The first event happened on 2030-06-01."), source("The second event happened on 2030-06-02.")]
    answer = table(sources, unit="hours", value="About one day; the exact hours are unknown.")
    assert execute(answer, sources) == "About one day; the exact hours are unknown."
    assert answer.slots[0].values[0].operation == "none"
