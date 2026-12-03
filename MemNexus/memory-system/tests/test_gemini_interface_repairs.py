"""Cross-domain fixed-input checks for interpretation/execution interfaces."""
from copy import deepcopy
from datetime import date, datetime

import pytest

from agent_memory.grounding import assistant_focus, _source_event
from agent_memory.synthesis import (
    AnswerTable, validate_table, render_table, _bound_time_interval,
)
from agent_memory.temporal import derive_times, resolve_time_references, calendar_difference_parts
from test_scalar_unit_normalization import case
from test_bound_temporal_operations import source, operand, table, execute
from test_evidence_grades import turn


@pytest.mark.parametrize("value,target,unit,expected", [
    ("1 day a week", "How many days a week do I practice?", "days", "1 day a week"),
    ("1 days/week", "How many days per week do I practice?", "days", "1 day/week"),
    ("1 time weekly", "How many times weekly do I practice?", "times", "1 time weekly"),
    ("1 day a week", "How many days a week and hours a day do I practice?", "days", "1 day a week"),
])
def test_scalar_number_and_rate_dimensions(value, target, unit, expected):
    result, sources = case(value, unit, ("1",), "count")
    result.slots[0].target = target
    validate_table(result, sources, [target], "count")
    assert render_table(result) == expected


def test_currency_formatting_retains_frequency():
    result, sources = case("$1,500 per month", "USD", ("1000", "500"), "sum")
    result.slots[0].target = "How many USD per month?"
    validate_table(result, sources, [result.slots[0].target], "text")
    assert render_table(result) == "1,500 USD per month"


@pytest.mark.parametrize("text,quote,expected", [
    ("Can you recommend an editor for me?", "I use a desktop computer.", False),
    ("What would you recommend for me?", "I enjoy hiking.", False),
    ("Give me your recommendation for a quiet holiday.", "I dislike crowds.", False),
    ("What did you recommend last time?", "I enjoy hiking.", True),
    ("Which editor have you suggested previously?", "I enjoy hiking.", True),
    ("Tell me about your previous response.", "I enjoy hiking.", True),
    ("What was your recommendation for a camera?", "I enjoy hiking.", True),
    ("What was the assistant's advice on camera setup?", "I enjoy hiking.", True),
    ("Do you remember your advice about cameras?", "I enjoy hiking.", True),
    ("What is your advice about cameras?", "I enjoy hiking.", False),
    ("你能推荐一个工具吗？", "I enjoy hiking.", False),
    ("你之前推荐过哪个工具？", "I enjoy hiking.", True),
])
def test_advice_and_historical_assistant_voice(text, quote, expected):
    assert assistant_focus(text) is expected
    event = _source_event(turn("user-source", quote), 0, quote, 0, assistant_focus(text))
    assert event["evidence_grade"] == ("secondary" if expected else "primary")






















def test_time_execution_cannot_borrow_assertion_from_another_clause():
    sources = [source("I run regularly. Did I return on May 3, 2030?")]
    bound = operand(sources, 1, "return")
    with pytest.raises(ValueError, match="assertion quote"):
        execute(table(sources, operation="time_since", inputs=[bound]), sources, as_of="2030-05-10")


def test_a_negative_predicate_can_be_the_requested_duration():
    sources = [source("I haven't worked since May 3, 2030.")]
    bound = operand(sources, 1, "period without work")
    assert execute(table(sources, operation="time_since", inputs=[bound]), sources, as_of="2030-05-10") == "7 days ago"






@pytest.mark.parametrize("phrase", ["a week ago", "two weeks ago", "a month ago", "one year ago"])
def test_elapsed_date_bounds_have_one_owner(phrase):
    stamp = "2024-03-31T23:30:00-07:00"
    text = f"I received the package {phrase}."
    sources = [source(text, stamp)]
    result = table(sources, operation="time_since", inputs=[operand(sources, 1, "receipt")])
    ref, = resolve_time_references(text, source_time=stamp)
    indexed, = derive_times(text, datetime.fromisoformat(stamp))
    bounds = _bound_time_interval(result.slots[0].values[0].inputs[0], sources)
    assert (ref.start, ref.end_exclusive) == (indexed.start, indexed.end_exclusive)
    assert tuple(x.isoformat() for x in bounds) == (ref.start, ref.end_exclusive)


def test_selected_time_can_have_a_separate_explicit_quote_from_same_event():
    sources = [source("I received the parcel with a colleague today.")]
    bound = operand(sources, 1, "parcel receipt", quote="I received the parcel")
    bound["supports"].append({"source_id":1,"quote":"with a colleague today"})
    assert execute(table(sources, operation="time_since", inputs=[bound]), sources, as_of="2030-06-04") == "3 days ago"


def test_calendar_remainder_is_exact_and_keeps_requested_unit():
    start, end = date(2031, 3, 2), date(2031, 5, 9)
    assert (end - start).days == 68
    assert calendar_difference_parts(start, end, "months") == "2 months and 7 days"
