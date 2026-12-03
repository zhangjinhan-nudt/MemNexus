"""Literal request operands provide optional locating signals, never truth gates."""

from test_reading_units import make_hit, make_turn

from agent_memory.grounding import _ReadingCandidate, _reading_support, ground_evidence
from agent_memory.models import AnswerContract, AnswerOutput, QueryPlan, normalize_request_contract
from agent_memory.prompt_codec import synthesis_request_payload


QUESTION = "How long after joining Orion did I relocate to Harbor City?"


def plan(operands=()):
    return QueryPlan(route="none", query_type="temporal", answer_contract=AnswerContract(outputs=[
        AnswerOutput(output_id="gap", question_span=QUESTION, operator="duration", subjects=["user"],
                     operand_spans=list(operands))]))


def test_operands_are_optional_for_old_saved_plans():
    old = plan().model_dump()
    del old["answer_contract"]["outputs"][0]["operand_spans"]
    loaded = QueryPlan.model_validate(old)
    assert loaded.answer_contract.outputs[0].operand_spans == []


def test_empty_operands_cost_no_reader_tokens_and_populated_operands_remain_visible():
    assert "operand_spans" not in synthesis_request_payload(plan().answer_contract)["outputs"][0]
    operands = ["joining Orion", "relocate to Harbor City"]
    payload = synthesis_request_payload(plan(operands).answer_contract)
    assert payload["outputs"][0]["operand_spans"] == operands


def test_unanchored_operand_is_dropped_without_dropping_other_requests_or_refusing():
    p, notes = normalize_request_contract(QUESTION, plan([
        " joining Orion ", "relocate to Harbor City", "the answer is 90 days", "joining Orion"]))
    assert p.answer_contract.outputs[0].operand_spans == ["joining Orion", "relocate to Harbor City"]
    assert p.answer_contract.outputs[0].question_span == QUESTION
    assert notes == ["request_contract:unanchored_operands_omitted:gap"]


def test_same_subject_has_separate_event_locating_signals():
    texts = ["Joining Orion happened on January 1, 2025.",
             "I decided to relocate to Harbor City on April 1, 2025.",
             "Orion publishes research about distant galaxies."]
    turns = [make_turn(str(i), text, sequence=i*10, role="user") for i, text in enumerate(texts)]
    candidates = [_ReadingCandidate(make_hit(t, t.events[0].content), t.turn_id, i+1, i+1)
                  for i, t in enumerate(turns)]
    features, weights = _reading_support(candidates, QUESTION,
                                        plan(["joining Orion", "relocate to Harbor City"]))
    start = ("gap", "operand", "joining Orion")
    end = ("gap", "operand", "relocate to Harbor City")
    assert features[candidates[0].key][start] > features[candidates[1].key][start]
    assert features[candidates[1].key][end] > features[candidates[0].key][end]
    assert abs(sum(weights.values()) - 1.0) < 1e-12


def test_operand_absence_or_semantic_mismatch_never_filters_a_source():
    # An explicit duration need not repeat either request phrase or a parseable
    # date. It remains readable even if the optional locating hints miss it.
    text = "The move happened exactly ninety days later."
    turn = make_turn("relative", text, role="user")
    result = ground_evidence(QUESTION, plan(["joining Orion", "relocate to Harbor City"]),
        [make_hit(turn, text)], session_id="s", current_turns=[turn], resolved_turns={turn.turn_id: turn},
        blocked_events=set(), budget=1000)
    assert text in " ".join(e["text"] for h in result.sources for e in h.metadata["source_events"])
    assert result.trace.context_serialized_chars <= 1000


def test_runtime_budget_uses_valid_complementary_spans_only(tmp_path, monkeypatch):
    import asyncio
    import agent_memory.runtime as runtime_module
    from agent_memory.models import Scope
    from agent_memory.prompt_codec import SOURCE_CATALOG_OVERHEAD
    from agent_memory.runtime import MemoryRuntime
    from agent_memory.settings import Settings

    class CapturedBudget(BaseException):
        pass

    async def check(operands, expected_total):
        class Model:
            async def plan(self, *args, **kwargs):
                return plan(operands)
            async def synthesize(self, *args, **kwargs):
                raise AssertionError("Budget capture must stop before generation")

        runtime = MemoryRuntime(Settings(db_path=tmp_path/f"memory-{expected_total}-{len(operands)}.sqlite3",
            planner_mode="model", complex_prompt_token_limit=22000, evidence_grounding_enabled=True), model=Model())
        scope = Scope(tenant_id="tenant", owner_id="owner")
        session = runtime.store.create_session(scope, "request", "project")
        captured = []
        def capture(query, requested_plan, hits, **options):
            captured.append(options["budget"] + SOURCE_CATALOG_OVERHEAD)
            raise CapturedBudget
        monkeypatch.setattr(runtime_module, "ground_evidence", capture)
        try:
            try:
                await runtime.answer(scope, session.session_id, QUESTION, prepare=False, accelerate=False)
            except CapturedBudget:
                pass
            else:
                raise AssertionError("Expected grounding budget capture")
            assert captured == [expected_total]
        finally:
            await runtime.close()

    async def run():
        await check([], 8000)
        await check(["joining Orion"], 8000)
        await check(["joining Orion", "relocate to Harbor City"], 11500)
        await check(["invented date", "invented location"], 8000)
    asyncio.run(run())
