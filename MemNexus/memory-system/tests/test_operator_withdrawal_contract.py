"""Withdrawal retains established count/sum, ordinary inference, and temporal safety."""
import pytest

from agent_memory.synthesis import AnswerTable, BoundInput, SupportedValue, binding_audit, validate_table, render_table
from test_bound_temporal_operations import execute, source, operand, table, QUESTION
from test_scalar_unit_normalization import case


def test_public_schema_contains_no_withdrawn_operator_or_input_unit():
    assert 'difference' not in SupportedValue.model_json_schema()['properties']['operation']['enum']
    assert 'amount_unit' not in BoundInput.model_fields
    with pytest.raises(ValueError):
        SupportedValue(operation='difference')


@pytest.mark.parametrize('operation', ['count', 'sum'])
def test_existing_count_and_sum_still_reject_contradictory_displays(operation):
    answer, sources = case('99', 'items', ('3', '2'), operation)
    with pytest.raises(ValueError, match='provided value'):
        validate_table(answer, sources, [answer.slots[0].target], 'count')


def test_ordinary_conditional_inference_is_not_replaced_by_scalar_execution():
    quote = 'If both estimates are accurate, the gap is approximately 11 points.'
    answer = AnswerTable.model_validate({'slots': [{'target': QUESTION, 'derivation': 'Preserve the condition.',
        'values': [{'value': quote, 'basis': 'inference', 'operation': 'none',
                    'supports': [{'source_id': 1, 'quote': quote}]}]}]})
    sources = [source(quote)]
    validate_table(answer, sources, [QUESTION], 'text')
    assert render_table(answer) == quote
    assert 'computed_scalar' not in binding_audit(answer)


@pytest.mark.parametrize('has_reference', [False, True])
def test_unsupported_subday_unit_keeps_old_explicitly_unexecuted_inference(has_reference):
    sources = [source('Yesterday the first process took 12 minutes.'),
               source('Today the second process took 7 minutes.')]
    inputs = [operand(sources, i + 1, f'process {i}') for i in range(2)]
    for bound, amount in zip(inputs, ('12', '7')):
        bound['amount'] = amount
        if not has_reference:
            bound.pop('time_ref')
    answer = table(sources, unit='minutes', value='5 minutes faster', inputs=inputs)
    assert execute(answer, sources) == '5 minutes faster'
    audit = binding_audit(answer)
    assert not audit['computed_temporal']
    assert audit['not_executed_temporal']


@pytest.mark.parametrize('fault', ['source', 'reference', 'quote'])
def test_restored_representation_fallback_does_not_hide_concrete_binding_errors(fault):
    sources = [source('Yesterday the first process took 12 minutes.'),
               source('Today the second process took 7 minutes.')]
    inputs = [operand(sources, i + 1, f'process {i}') for i in range(2)]
    for bound, amount in zip(inputs, ('12', '7')):
        bound['amount'] = amount
    if fault == 'source':
        inputs[0]['time_ref']['source_id'] = 99
    elif fault == 'reference':
        inputs[0]['time_ref']['reference'] = 99
    else:
        inputs[0]['supports'][0]['quote'] = 'the first process'
    with pytest.raises(ValueError):
        execute(table(sources, unit='minutes', value='5 minutes faster', inputs=inputs), sources)
