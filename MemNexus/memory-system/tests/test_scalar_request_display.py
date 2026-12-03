"""An exact requested frequency is display context, not a second computation."""
from copy import deepcopy

import pytest

from agent_memory.synthesis import render_table, validate_table, validation_feedback
from test_scalar_unit_normalization import case


@pytest.mark.parametrize("value,unit,target,operation,amounts,expected", [
    ("2 days a week", "days", "How many days a week do I practice?", "count", ("1", "1"), "2 days a week"),
    ("2 batches per hour", "batches", "How many batches per hour are produced?", "count", ("1", "1"), "2 batches per hour"),
    ("0.750 credits each month", "credits", "How many credits per month do these entries total?", "sum", ("1.25", "-0.5"), "0.75 credits each month"),
    ("2 a day", "requests", "How many requests every day?", "count", ("1", "1"), "2 requests a day"),
])
def test_requested_rate_keeps_exact_scalar_and_qualifier(value, unit, target, operation, amounts, expected):
    table, sources = case(value, unit, amounts, operation)
    table.slots[0].target = target
    original_inputs = deepcopy(table.slots[0].values[0].inputs)
    assert validation_feedback(table, ValueError("other error")) == "other error"
    validate_table(table, sources, [target], "text")
    assert render_table(table) == expected
    assert table.slots[0].values[0].inputs == original_inputs
    validate_table(table, sources, [target], "text")
    assert render_table(table) == expected


@pytest.mark.parametrize("value,target", [
    ("3 days a week", "How many days a week?"),
    ("2 days a month", "How many days a week?"),
    ("2 hours a week", "How many days a week?"),
    ("about 2 days a week", "How many days a week?"),
    ("2 days a week if work allows", "How many days a week?"),
    ("2 days a week", "How many days in total?"),
    ("2 days a week", "Was it per week or per month?"),
    ("2 days or 3 days a week", "How many days a week?"),
])
def test_rate_normalization_does_not_suppress_real_conflicts(value, target):
    table, sources = case(value, "days", ("1", "1"), "count")
    table.slots[0].target = target
    with pytest.raises(ValueError, match="Declared operation"):
        validate_table(table, sources, [target], "text")
    assert "Declared operation" in validation_feedback(table, ValueError("other error"))
