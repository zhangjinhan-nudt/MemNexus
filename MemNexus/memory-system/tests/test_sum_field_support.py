"""Quantity dependencies must survive evidence selection without explicit digits."""
import pytest
from agent_memory.grounding import ground_evidence
from agent_memory.models import QueryPlan, AnswerContract, AnswerOutput
from test_reading_units import make_turn, make_hit, visible

@pytest.mark.parametrize("relation", [
    "The second lamp cost the same as the first lamp.",
    "The second lamp cost half as much as the first lamp.",
])
def test_sum_keeps_relative_quantity_premise_under_budget(relation):
    texts = ["The first lamp cost $100.", relation,
             "I want to track the total cost of the lamps and organize the lamp purchase expenses."]
    turns = [make_turn(str(i), t, sequence=i*20+1, role="user") for i,t in enumerate(texts)]
    hits = [make_hit(t, texts[i], rank=[2,3,1][i]) for i,t in enumerate(turns)]
    for i,h in enumerate(hits):
        h.metadata.update(subject="Alex", predicate=["first lamp purchase", "second lamp purchase", "expense organization"][i])
    q = "What is the total cost of the two lamps?"
    plan = QueryPlan(answer_contract=AnswerContract(outputs=[AnswerOutput(
        output_id="total", question_span=q, operator="sum", subjects=["Alex"],
        relation="lamp purchase cost", retrieval_relations=[("Alex", "first lamp purchase"), ("Alex", "second lamp purchase")])]))
    out = ground_evidence(q, plan, hits, session_id="s", current_turns=[],
        resolved_turns={t.turn_id:t for t in turns}, blocked_events=set(), budget=1200, max_sources=20)
    assert texts[0] in visible(out.sources)
    assert relation in visible(out.sources)
