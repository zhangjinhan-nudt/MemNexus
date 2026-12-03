"""List-position isolation against the approved semantic-operand planner baseline."""
import asyncio
import hashlib
import json

import pytest
from test_request_binding_integration import ScriptedChat, prompt_data

from agent_memory.models import AnswerContract, AnswerOutput, QueryPlan
from agent_memory.prompt_codec import synthesis_request_payload
from agent_memory.providers import CallableModel

CONTEXT = {"relation_catalog": [["person", "first draft", "one", None]], "query_time": "2025-02-10"}
# Approved 2026-12-01 planner baseline: the optional operand_spans schema and
# its two locating-hint instructions are intentional shared-prompt changes.
# Isolated ScriptedChat captures verified that removing exactly those additions
# reproduces interfaces_v3 bytes for all four questions. Audit evidence lives in
# reports/gemini_followup_20261201/planner_request_audit/. These hashes pin the
# new planner baseline; nonordinal member_positions isolation remains required.
CURRENT_PLANNER_PROMPTS = [
    ("How many days passed between the workshop and the exhibition?",
     "3fb35ab9d1d7c98357d86f6d57d3d6f765cea39932e6a8c65030489383779fe0"),
    ("Which coastal dish did you recommend if fresh fruit was available?",
     "f2c3a24469f246b927ff04b98bd22d159a836a7fcb8a466721513b049e4eb757"),
    ("What exercise would fit my preference for short outdoor sessions?",
     "ef46c35b6f2cb6d927be634b898340b69524ea066ec70f71f04b862219ea3c0f"),
    ("Where does Mira live?",
     "4adc5ede244c5c75f47db67eb110bc8538ec8a36578f384d2a7b7e8ed5517dc1"),
]


@pytest.mark.parametrize("question,expected_sha256", CURRENT_PLANNER_PROMPTS)
def test_nonordinal_planner_request_matches_approved_operand_baseline(question, expected_sha256):
    chat = ScriptedChat({"route": "both"})
    asyncio.run(CallableModel(chat, output_language="en").plan(question, CONTEXT))
    assert len(chat.prompts) == 1
    prompt = chat.prompts[0]
    assert "member_positions" not in prompt
    assert '"operand_spans"' in prompt
    # The catalog contains 'first'; only the original query enables the field.
    assert "first draft" in prompt
    assert hashlib.sha256(prompt.encode()).hexdigest() == expected_sha256


@pytest.mark.parametrize("ordinal,position", [("first", 1), ("fifth", 5), ("27th", 27), ("twenty-seventh", 27)])
def test_literal_ordinal_keeps_semantic_binding_in_the_same_planner_call(ordinal, position):
    question = f"Which was the {ordinal} configuration?"
    chat = ScriptedChat({"route": "both", "answer_contract": {"outputs": [{
        "output_id": "configuration", "question_span": question, "member_positions": [position],
    }]}})
    plan = asyncio.run(CallableModel(chat, output_language="en").plan(question, CONTEXT))
    assert len(chat.prompts) == 1
    assert '"member_positions"' in chat.prompts[0]
    assert "Leave it empty for event chronology" in chat.prompts[0]
    assert plan.answer_contract.outputs[0].member_positions == [position]


def test_empty_member_positions_are_omitted_only_from_reader_payload():
    question = "Where does Mira live?"
    contract = AnswerContract(outputs=[AnswerOutput(output_id="city", question_span=question, operator="set")])
    encoded = synthesis_request_payload(contract)
    assert "member_positions" not in encoded["outputs"][0]
    assert contract.outputs[0].model_dump()["member_positions"] == []
    assert json.loads(contract.model_dump_json())["outputs"][0]["member_positions"] == []
    chat = ScriptedChat({"slots": [{"target": question, "derivation": "No supplied sources.",
                                   "values": [], "missing": "No supplied sources."}]})
    plan = QueryPlan(answer_contract=contract)
    asyncio.run(CallableModel(chat, output_language="en").synthesize(question, plan, []))
    assert len(chat.prompts) == 1
    assert "member_positions" not in prompt_data(chat.prompts[0])["request_contract"]["outputs"][0]


def test_nonempty_member_position_is_not_compacted_away():
    contract = AnswerContract(outputs=[AnswerOutput(
        output_id="configuration", question_span="Which was the fifth configuration?", member_positions=[5])])
    assert synthesis_request_payload(contract)["outputs"][0]["member_positions"] == [5]
