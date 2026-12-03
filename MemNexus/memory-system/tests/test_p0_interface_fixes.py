"""Unit & mechanism regression tests for clean upstream semantic-deterministic interfaces.

All tests are synthetic, provider-free, and domain-agnostic; no benchmark IDs,
gold answers, or post-repair fallback mutations are encoded in production logic.
"""
import asyncio
from datetime import UTC, datetime

import pytest

from agent_memory.evidence_policy import assertion_supported
from agent_memory.grounding import _source_event, ground_evidence, source_payload
from agent_memory.models import (
    AnswerContract,
    AnswerOutput,
    Candidate,
    Event,
    Evidence,
    ExtractionResult,
    ExtractionWindow,
    Hit,
    QueryPlan,
    Scope,
    Session,
    Turn,
    TurnInput,
)
from agent_memory.prompt_codec import make_synthesis_source_cost, ordered_sources, synthesis_source_cost
from agent_memory.providers import ModelOutputError, _validate_evidence
from agent_memory.runtime import MemoryRuntime
from agent_memory.settings import Settings
from agent_memory.synthesis import (
    AnswerTable,
    render_table,
    validate_table,
    validation_feedback,
)


def _turn(tid: str, content: str, *, role: str = "user", seq: int = 1, month: int = 1, day: int = 1) -> Turn:
    return Turn(
        turn_id=tid,
        session_id="s",
        request_id=tid,
        sequence=seq,
        events=[
            Event(
                role=role,
                speaker="User" if role == "user" else "Assistant",
                content=content,
                occurred_at=datetime(2025, month, day, 12, 0, tzinfo=UTC),
            )
        ],
    )


def _hit(turn: Turn, text: str | None = None, *, rank: int = 1, channels: dict | None = None, origin: str = "compressed_memory") -> Hit:
    quote = turn.events[0].content if text is None else text
    start = turn.events[0].content.index(quote)
    meta = {
        "origin": origin,
        "status": "active",
        "assertion": "stated",
        "evidence": [{"turn_id": turn.turn_id, "event_index": 0, "quote": quote, "start": start, "end": start + len(quote)}],
        "source_events": [_source_event(turn, 0, quote, start)],
        "retrieval_rank": rank,
    }
    if channels is not None:
        meta["retrieval_channel_ranks"] = channels
    return Hit(content=quote, score=1.0 / (1 + rank), source_file=f"[turn:{turn.turn_id}]", chunk_id=turn.turn_id, metadata=meta)


# ---------------------------------------------------------------------------
# 1. Selector, RRF consensus & reading-unit completeness
# ---------------------------------------------------------------------------

def test_p0a_top_ranked_rich_memory_beats_short_low_rank_snippet_after_saturation():
    question = "Which two organizations did you mention for safety standards?"
    plan = QueryPlan(
        route="none",
        query_type="inference",
        answer_contract=AnswerContract(
            outputs=[
                AnswerOutput(
                    output_id="orgs",
                    question_span="two organizations you mentioned for safety standards",
                    operator="set",
                    subjects=["organizations"],
                    relation="safety standards",
                    count_unit="entity",
                )
            ]
        ),
    )
    t_first = _turn("t1", "Organization One has strong safety standards and training.", seq=1, role="assistant")
    t_rich = _turn(
        "t2",
        "Organization Two also prioritizes employee safety and well-being with extensive benefits, "
        + "comprehensive workplace training programs, and annual audits. " * 6,
        seq=2,
        role="assistant",
    )
    t_short_noise = _turn("t3", "Thanks, noted.", seq=3, role="user")
    hits = [
        _hit(t_first, rank=1, channels={"short.lexical": 1}),
        _hit(t_rich, rank=3, channels={"indexed_sweep": 3}, origin="indexed_sweep"),
        _hit(t_short_noise, rank=40, origin="raw_fallback"),
    ]
    turns = [t_first, t_rich, t_short_noise]
    cost_t1 = synthesis_source_cost(hits[0], 1, needs_time=False)
    cost_t2 = synthesis_source_cost(hits[1], 2, needs_time=False)
    res = ground_evidence(
        question,
        plan,
        hits,
        session_id="s",
        current_turns=[],
        resolved_turns={t.turn_id: t for t in turns},
        blocked_events=set(),
        budget=cost_t1 + cost_t2 + 50,
        max_sources=10,
        source_cost=lambda h, sid: synthesis_source_cost(h, sid, needs_time=False),
    )
    selected_ids = {h.chunk_id for h in res.sources}
    assert "t2" in selected_ids
    assert "t3" not in selected_ids


def test_p0a_contract_set_operator_preserves_multi_item_list_reading_unit():
    text = (
        "Here are two examples of strong safety programs:\n\n"
        "1. Alpha Corp - " + "detailed safety culture and benefits. " * 10 + "\n\n"
        "2. Beta Transit - " + "comprehensive crew training and workplace safety. " * 10
    )
    t = _turn("list_turn", text, role="assistant")
    plan = QueryPlan(
        route="none",
        query_type="inference",
        answer_contract=AnswerContract(
            outputs=[
                AnswerOutput(
                    output_id="examples",
                    question_span="two examples of strong safety programs",
                    operator="set",
                    subjects=["companies"],
                    relation="safety programs",
                    count_unit="entity",
                )
            ]
        ),
    )
    h = _hit(t, text[:450], rank=1, origin="raw_fallback")
    res = ground_evidence(
        "Remind me of the two examples of strong safety programs?",
        plan,
        [h],
        session_id="s",
        current_turns=[t],
        resolved_turns={t.turn_id: t},
        blocked_events=set(),
        budget=5000,
    )
    visible = " ".join(e["text"] for s in res.sources for e in s.metadata["source_events"])
    assert "Alpha Corp" in visible and "Beta Transit" in visible


def test_p0a_single_output_anaphoric_span_retains_full_query_context():
    question = "I mentioned attending a ceramic workshop two weeks ago. Where was that event held?"
    plan = QueryPlan(
        route="none",
        query_type="fact",
        answer_contract=AnswerContract(
            outputs=[
                AnswerOutput(
                    output_id="loc",
                    question_span="Where was that event held?",
                    operator="direct",
                    subjects=["user"],
                    relation="attended ceramic workshop",
                    qualifier="two weeks ago",
                )
            ]
        ),
    )
    t_right = _turn("right", "I attended the ceramic workshop at Clayworks Studio.", seq=1, day=15)
    t_noise = _turn("noise", "The annual charity event was held at the harbor hall.", seq=2, day=5)
    hits = [
        _hit(t_noise, rank=10, origin="raw_fallback"),
        _hit(t_right, rank=2, channels={"long.semantic": 2}),
    ]
    res = ground_evidence(
        question,
        plan,
        hits,
        session_id="s",
        current_turns=[],
        resolved_turns={t_right.turn_id: t_right, t_noise.turn_id: t_noise},
        blocked_events=set(),
        max_sources=1,
        budget=4000,
    )
    assert [h.chunk_id for h in res.sources] == ["right"]


def test_rrf_cross_modality_consensus_beats_single_lexical_channel():
    t_noise = _turn("noise", "A long unrelated story matching common query words at lexical rank 1. " * 4, seq=1)
    t_consensus = _turn("cons", "User purchased a designer coat for $500 at the boutique.", seq=2)
    hits = [
        _hit(t_noise, rank=1, channels={"short.lexical": 1}),
        _hit(t_consensus, rank=6, channels={"long.semantic": 6, "long.lexical": 6}),
    ]
    res = ground_evidence(
        "What is the total luxury spend?",
        QueryPlan(route="none", query_type="fact"),
        hits,
        session_id="s",
        current_turns=[t_noise, t_consensus],
        resolved_turns={"noise": t_noise, "cons": t_consensus},
        blocked_events=set(),
        max_sources=1,
        budget=5000,
    )
    assert [h.chunk_id for h in res.sources] == ["cons"]


def test_p0a_duplicate_primary_context_defers_to_unseen_primary_evidence():
    t_seen = _turn("t_seen", "Visited the Natural History Museum last month.", seq=1)
    t_pad = _turn("t_pad", "Here is a long follow-up summary of dinosaur exhibits. " * 20, seq=2, role="assistant")
    t_gold = _turn("t_gold", "Attended the Ancient Civilizations exhibit at the Metropolitan Museum of Art.", seq=10)
    h_raw = _hit(t_seen, rank=1, origin="raw_fallback")
    h_dup = _hit(t_seen, rank=1, channels={"long.semantic": 1})
    h_dup.chunk_id = "mem_dup"
    h_gold = _hit(t_gold, rank=4, channels={"long.semantic": 4})
    plan = QueryPlan(
        route="none",
        query_type="fact",
        answer_contract={"outputs": [{"output_id": "venue", "question_span": "Where was that art event held?", "operator": "direct"}]},
    )
    turns = [t_seen, t_pad, t_gold]
    res = ground_evidence(
        "Where was the art event two weeks ago held?",
        plan,
        [h_raw, h_dup, h_gold],
        session_id="s",
        current_turns=turns,
        resolved_turns={t.turn_id: t for t in turns},
        blocked_events=set(),
        budget=1150,
    )
    visible = " ".join(e["text"] for s in res.sources for e in s.metadata["source_events"])
    assert "Metropolitan Museum of Art" in visible


def test_p0b_recommendation_query_uses_compact_variants_under_budget_overflow():
    turns = []
    hits = []
    for i in range(1, 3):
        tu = _turn(f"u{i}", f"User note {i} about editing timelines.", seq=i * 10, role="user")
        ta = _turn(f"a{i}", f"Assistant elaboration {i}. " + ("Extra background advice. " * 25), seq=i * 10 + 1, role="assistant")
        turns.extend([tu, ta])
        hits.append(_hit(tu, rank=i, channels={"short.semantic": i}))
    t_res = _turn(
        "a_res",
        "To dive deeper, I recommend: StudioCut Official Docs, CutLab YouTube Channel, and ProEdit Academy.",
        seq=50,
        role="assistant",
    )
    turns.append(t_res)
    hits.append(_hit(t_res, rank=3, origin="raw_fallback"))
    plan = QueryPlan(route="none", query_type="recommendation", semantic_queries=["resources to learn video editing"])
    res = ground_evidence(
        "Can you recommend some resources where I can learn more about video editing?",
        plan,
        hits,
        session_id="s",
        current_turns=turns,
        resolved_turns={t.turn_id: t for t in turns},
        blocked_events=set(),
        budget=1700,
    )
    visible = " ".join(e["text"] for s in res.sources for e in s.metadata["source_events"])
    assert "StudioCut Official Docs" in visible and "CutLab YouTube Channel" in visible


# ---------------------------------------------------------------------------
# 2. STM-LTM non-asserted session clue retention & cross-session visibility
# ---------------------------------------------------------------------------

def test_p0b_question_clue_cannot_be_stated_or_durable_but_survives_as_hypothetical_session():
    text = "Do you think 32 is considered young or old in the grand scheme of things?"
    t = _turn("q_age", text)
    window = ExtractionWindow(session=Session(session_id="s"), new_turns=[t], context_turns=[])
    stated = Candidate(
        content="The user is 32 years old.",
        subject="user",
        predicate="age",
        value="32",
        evidence=[Evidence(turn_id="q_age", event_index=0, quote=text)],
        assertion="stated",
        durable=True,
        scope_type="user",
    )
    with pytest.raises(ModelOutputError):
        _validate_evidence(window, ExtractionResult(candidates=[stated]))

    clue = Candidate(
        content="In a question, the user asked whether 32 is considered young or old (unconfirmed clue).",
        subject="user",
        predicate="age_clue",
        value="32 (asked if young or old)",
        evidence=[Evidence(turn_id="q_age", event_index=0, quote=text)],
        assertion="hypothetical",
        durable=False,
        scope_type="session",
    )
    _validate_evidence(window, ExtractionResult(candidates=[clue]))

    with pytest.raises(ModelOutputError, match="Unverified memory cannot be durable"):
        _validate_evidence(
            window,
            ExtractionResult(candidates=[clue.model_copy(update={"durable": True, "scope_type": "user"})]),
        )


# ---------------------------------------------------------------------------
# 3. Upstream speech-act, extraction-hint & composite-binding alignment
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text,quote,expected",
    [
        (
            "Can you suggest reminders for my gym sessions, which I usually go to at 7:00 pm on Mondays?",
            "which I usually go to at 7:00 pm on Mondays?",
            True,
        ),
        (
            "Can you recommend exercises for my tennis game, considering I used to play tennis competitively in high school?",
            "I used to play tennis competitively in high school",
            True,
        ),
        (
            "Could you suggest a recipe, since I avoid peanuts?",
            "I avoid peanuts",
            True,
        ),
        ("Do you think 32 is considered young or old?", "32 is considered young or old", False),
        ("Is my gym session usually at 7:00 pm?", "gym session usually at 7:00 pm", False),
        ("Did I play tennis competitively in high school?", "I play tennis competitively in high school", False),
        ("Can you suggest exercises, if I played tennis in high school?", "I played tennis in high school", False),
        ("Could you tell me whether I usually go to the gym at 7:00 pm?", "I usually go to the gym at 7:00 pm", False),
        ("Can you suggest reminders, which I might use if I start going at 7:00 pm?", "which I might use if I start going at 7:00 pm", False),
        ("Can you recommend a gym, where should I go at 7:00 pm?", "where should I go at 7:00 pm", False),
    ],
)
def test_p0c_embedded_self_report_vs_pure_and_conditional_questions(text, quote, expected):
    assert assertion_supported(text, quote) is expected


def test_extraction_hint_aligns_question_tail_subspan_with_full_asserted_event():
    full_text = "I am thinking of getting Max a new collar. Do you recommend anything that would suit a Golden Retriever like Max?"
    sub_quote = "a Golden Retriever like Max"
    t = _turn("m1", full_text, seq=1)
    h = _hit(t, text=sub_quote, rank=1)
    h.metadata["subject"] = "Max"
    h.metadata["predicate"] = "breed"
    h.metadata["value"] = "Golden Retriever"
    h.metadata["source_events"] = [_source_event(t, 0, full_text, 0)]
    payload = source_payload(h)
    spans = payload["source_events"][0]["extraction_hint"]["spans"]
    assert spans == [[0, len(full_text)]]
    assert assertion_supported(full_text, full_text[spans[0][0]:spans[0][1]], start=spans[0][0], end=spans[0][1])


def test_composite_value_with_bound_multi_request_inputs_validates_directly():
    t1 = _turn("t1", "I bought luxury boots for $800.", seq=1)
    t2 = _turn("t2", "I found a similar pair at a budget store for $50.", seq=2)
    sources = [_hit(t1, rank=1), _hit(t2, rank=2)]
    contract = AnswerContract(
        outputs=[
            AnswerOutput(output_id="luxury_price", question_span="luxury boots", operator="direct"),
            AnswerOutput(output_id="budget_price", question_span="budget store", operator="direct"),
        ]
    )
    tbl = AnswerTable.model_validate(
        {
            "slots": [
                {
                    "target": "What is the price difference between my luxury boots and the budget pair?",
                    "derivation": "$800 - $50 = $750.",
                    "values": [
                        {
                            "value": "$750",
                            "basis": "inference",
                            "operation": "time_difference",
                            "unit": "USD",
                            "request_binding": {"subject": "luxury boots and budget pair", "relation": "price difference", "match": "matched"},
                            "inputs": [
                                {
                                    "identity": "luxury boots",
                                    "statement": "paid $800",
                                    "supports": [{"source_id": 1, "quote": "I bought luxury boots for $800."}],
                                    "qualification": {"request_id": "luxury_price", "match": "matched"},
                                },
                                {
                                    "identity": "budget pair",
                                    "statement": "found for $50",
                                    "supports": [{"source_id": 2, "quote": "for $50."}],
                                    "qualification": {"request_id": "budget_price", "match": "matched"},
                                },
                            ],
                        }
                    ],
                }
            ]
        }
    )
    validate_table(
        tbl,
        sources,
        ["What is the price difference between my luxury boots and the budget pair?"],
        "text",
        request_contract=contract,
    )
    assert render_table(tbl, sources) == "$750"


def test_validation_feedback_bundles_independent_errors_and_user_snippets():
    t_user = _turn("u1", "I prefer hotels with great skyline views and a rooftop lounge.", seq=1, role="user")
    t_asst = _turn("a1", "You could try local cultural centers or community boards.", seq=2, role="assistant")
    sources = [_hit(t_user, rank=1), _hit(t_asst, rank=2)]
    tbl = AnswerTable.model_validate(
        {
            "slots": [
                {
                    "target": "Can you suggest a venue?",
                    "derivation": "No specific venue is listed.",
                    "coverage": "unavailable",
                    "missing": "No venue in the target city is mentioned.",
                    "missing_kind": "necessary_premise",
                    "values": [
                        {
                            "value": "Consider local cultural centers.",
                            "basis": "recommendation",
                            "supports": [{"source_id": 2, "quote": "local cultural centers"}],
                        }
                    ],
                }
            ]
        }
    )
    with pytest.raises(ValueError) as exc_info:
        validate_table(tbl, sources, ["Can you suggest a venue?"], "text")
    fb = validation_feedback(tbl, exc_info.value, sources=sources)
    assert "Coverage representation conflict" in fb
    assert "Personalized recommendations require a quoted user assertion" in fb
    assert "Sources containing eligible user assertions: 1." in fb
    assert "skyline views" in fb


# ---------------------------------------------------------------------------
# 4. Performance helpers & temporal interval reuse
# ---------------------------------------------------------------------------

def test_p1b_make_synthesis_source_cost_and_ordered_sources():
    t = _turn("t1", "First sentence here. Second sentence later.", seq=1, day=20)
    h1 = _hit(t, "Second sentence later.", rank=1)
    h2 = _hit(t, "First sentence here.", rank=2)
    ordered = ordered_sources([h1, h2])
    assert [sid for sid, _ in ordered] == [2, 1]

    measure = make_synthesis_source_cost(needs_time=True)
    assert getattr(measure, "_id_digit_cost", False) is True
    for sid in (1, 9, 10, 99, 100):
        assert measure(h1, sid) == synthesis_source_cost(h1, sid, needs_time=True)


def test_p2a_elapsed_units_ago_reuses_offset_intervals_without_calendar_month_widening():
    t_rearr = _turn("t1", "I rearranged the furniture three weeks ago.", seq=1, month=5, day=26)
    t_rug = _turn("t2", "I got a new area rug a month ago.", seq=2, month=5, day=26)
    t_cal = _turn("t3", "I painted the hallway in April.", seq=3, month=5, day=26)
    sources = [_hit(t_rearr, rank=1), _hit(t_rug, rank=2), _hit(t_cal, rank=3)]

    tbl = AnswerTable.model_validate(
        {
            "slots": [
                {
                    "target": "How long had I been using the rug when I rearranged the furniture?",
                    "derivation": "Rug acquired a month ago; furniture rearranged three weeks ago.",
                    "values": [
                        {
                            "value": "about one week",
                            "operation": "time_difference",
                            "unit": "days",
                            "inputs": [
                                {
                                    "identity": "got rug",
                                    "statement": "got a new area rug a month ago",
                                    "supports": [{"source_id": 2, "quote": "I got a new area rug a month ago."}],
                                    "time_ref": {"source_id": 2, "source_event": 1, "reference": 1},
                                },
                                {
                                    "identity": "rearranged furniture",
                                    "statement": "rearranged the furniture three weeks ago",
                                    "supports": [{"source_id": 1, "quote": "I rearranged the furniture three weeks ago."}],
                                    "time_ref": {"source_id": 1, "source_event": 1, "reference": 1},
                                },
                            ],
                        }
                    ],
                }
            ]
        }
    )
    validate_table(tbl, sources, ["How long had I been using the rug when I rearranged the furniture?"], "duration")
    assert render_table(tbl, sources) == "7 to 10 days"

    cal_tbl = AnswerTable.model_validate(
        {
            "slots": [
                {
                    "target": "How long between painting in April and rearranging?",
                    "derivation": "Painted in April; rearranged three weeks ago.",
                    "values": [
                        {
                            "value": "",
                            "operation": "time_difference",
                            "unit": "days",
                            "inputs": [
                                {
                                    "identity": "painted",
                                    "statement": "painted the hallway in April",
                                    "supports": [{"source_id": 3, "quote": "I painted the hallway in April."}],
                                    "time_ref": {"source_id": 3, "source_event": 1, "reference": 1},
                                },
                                {
                                    "identity": "rearranged",
                                    "statement": "rearranged the furniture three weeks ago",
                                    "supports": [{"source_id": 1, "quote": "I rearranged the furniture three weeks ago."}],
                                    "time_ref": {"source_id": 1, "source_event": 1, "reference": 1},
                                },
                            ],
                        }
                    ],
                }
            ]
        }
    )
    validate_table(cal_tbl, sources, ["How long between painting in April and rearranging?"], "duration")
    assert render_table(cal_tbl, sources) == "5 to 34 days"
