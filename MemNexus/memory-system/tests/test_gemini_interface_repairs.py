"""Cross-domain fixed-input checks for interpretation/execution interfaces."""
from copy import deepcopy
from datetime import UTC, date, datetime

import pytest

from agent_memory.grounding import (
    _allowed_ranges_fn, _coalesce_source_events, _source_event,
    assistant_focus, ground_evidence, source_payload,
)
from agent_memory.models import AnswerContract, AnswerOutput, Event, Hit, QueryPlan, Turn
from agent_memory.prompt_codec import make_synthesis_source_cost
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
    assert calendar_difference_parts(date(2031, 4, 1), date(2031, 5, 1), "weeks") == "4 weeks and 2 days"
    assert calendar_difference_parts(date(2031, 2, 26), date(2031, 3, 20), "weeks") == "3 weeks and 1 day"


def test_declarative_who_relative_clause_before_polite_question_is_supported():
    from agent_memory.evidence_policy import assertion_supported

    mixed = (
        "I am visiting my colleagues Clara and Owen, who I met at a seminar about a month ago, "
        "and I was wondering if you could recommend a quiet cafe nearby?"
    )
    assert assertion_supported(mixed, "my colleagues Clara and Owen, who I met at a seminar about a month ago")
    assert not assertion_supported(mixed, "if you could recommend a quiet cafe nearby")
    interrogative = "I am heading to the seminar now, who did you invite, and should I reserve seats?"
    assert not assertion_supported(interrogative, "who did you invite")


def test_omitted_scalar_unit_recovers_only_when_number_target_and_quote_agree():
    quote = "Phase A lasted 3 years and Phase B took 5 years to finish."
    hit = source(quote)
    question = "How many years in total did Phase A and Phase B take?"
    raw = {
        "slots": [{
            "target": question,
            "derivation": "3 years plus 5 years equals 8 years.",
            "values": [{
                "operation": "sum",
                "unit": "",
                "value": "8 years",
                "inputs": [
                    {"identity": "Phase A", "statement": "Phase A lasted 3 years", "amount": "3",
                     "supports": [{"source_id": 1, "quote": quote}]},
                    {"identity": "Phase B", "statement": "Phase B took 5 years", "amount": "5",
                     "supports": [{"source_id": 1, "quote": quote}]},
                ],
            }],
        }],
    }
    valid = AnswerTable.model_validate(raw)
    validate_table(valid, [hit], [question], "duration")
    assert render_table(valid) == "8 years"
    assert valid.slots[0].values[0].unit == "years"

    wrong_number = deepcopy(raw)
    wrong_number["slots"][0]["values"][0]["value"] = "9 years"
    with pytest.raises(ValueError, match="Declared operation"):
        validate_table(AnswerTable.model_validate(wrong_number), [hit], [question], "duration")

    wrong_unit = deepcopy(raw)
    wrong_unit["slots"][0]["values"][0]["value"] = "8 months"
    with pytest.raises(ValueError, match="Declared operation"):
        validate_table(AnswerTable.model_validate(wrong_unit), [hit], [question], "duration")


def test_duplicate_time_ref_localization_identifies_failing_second_operand():
    sources = [source("I shipped the crate on the 10th of May and it docked on the 18th.")]
    inputs = [
        operand(sources, 1, "ship date", reference=1, quote="I shipped the crate on the 10th of May"),
        operand(sources, 1, "dock date", reference=1, quote="it docked on the 18th"),
    ]
    with pytest.raises(ValueError) as caught:
        execute(table(sources, inputs=inputs), sources)
    msg = str(caught.value)
    assert "for input 2 ('dock date')" in msg
    assert "Both temporal inputs point to this exact same time_ref" in msg


def test_count_rejects_non_unit_input_amounts_while_preserving_unit_and_none_amounts():
    # Non-unit amounts on operation='count' are a structural contradiction (not silently ignored).
    bad, sources = case("", "modules", ("6", "9"), "count")
    with pytest.raises(ValueError, match="ignoring non-unit input amounts"):
        validate_table(bad, sources, ["Result"], "count")

    # Unit amount='1' and amount=None remain valid for operation='count'.
    unit_one, sources_one = case("", "modules", ("1", "1"), "count")
    validate_table(unit_one, sources_one, ["Result"], "count")
    assert render_table(unit_one) == "2 modules"

    none_amt, sources_none = case("", "modules", ("1", "1"), "count")
    for inp in none_amt.slots[0].values[0].inputs:
        inp.amount = None
    validate_table(none_amt, sources_none, ["Result"], "count")
    assert render_table(none_amt) == "2 modules"


def test_archived_collection_retains_all_members_and_coalesces_authorized_lines():
    body = (
        "Overview of regional water treatment facilities across the district. "
        "Each site operates a distinct sequence of unit processes tailored to its raw water source.\n\n"
        "1. North Plant:\n"
        "* Intake screening: Filters coarse debris from incoming river water.\n"
        "* Coagulation: Binds fine suspended particles into settleable flocs.\n"
        "* Sedimentation: Settles heavy flocs out of the primary clarification basin.\n"
        "* Filtration: Passes clarified water through dual-media sand and carbon beds.\n\n"
        "2. South Plant:\n"
        "* Desalination: Uses high-pressure reverse osmosis membranes to remove dissolved salts from brackish water.\n"
        "* Remineralization: Restores calcium and magnesium minerals to stabilize pH across distribution mains.\n"
        "* UV disinfection: Inactivates residual waterborne pathogens using medium-pressure ultraviolet lamps.\n"
        "* Storage pumping: Transfers treated water into elevated municipal reservoirs for peak-hour demand.\n\n"
        "3. East Plant:\n"
        "* Aeration: Strips dissolved gases and oxidizes soluble iron and manganese from deep well water.\n"
        "* Softening: Precipitates hardness ions through lime-soda ash dosing in upflow contactors.\n"
        "* Chloramination: Maintains a stable secondary disinfectant residual throughout long transmission lines."
    )
    t_old = Turn(
        turn_id="t_plant",
        session_id="archived_s1",
        request_id="req1",
        sequence=1,
        events=[Event(role="assistant", content=body, occurred_at=datetime(2025, 4, 1, 10, 0, tzinfo=UTC))],
    )
    lines = [
        "1. North Plant:",
        "* Intake screening: Filters coarse debris from incoming river water.",
        "* Coagulation: Binds fine suspended particles into settleable flocs.",
        "* Sedimentation: Settles heavy flocs out of the primary clarification basin.",
        "* Filtration: Passes clarified water through dual-media sand and carbon beds.",
    ]
    refs = [{"turn_id": "t_plant", "event_index": 0, "quote": line} for line in lines]
    hit = Hit(
        content=lines[0],
        score=0.95,
        source_file="[memory:mem_north]",
        chunk_id="mem_north:1",
        metadata={
            "memory_id": "mem_north",
            "version": 1,
            "tier": "short",
            "session_id": "archived_s1",
            "origin": "compressed_memory",
            "collection_span_cap": 5,
            "source_support_status": "authorized_session_quote",
            "evidence": refs,
        },
    )
    plan = QueryPlan(
        query_type="set",
        answer_contract=AnswerContract(outputs=[
            AnswerOutput(output_id="o1", question_span="what stages are used at North Plant", operator="set"),
        ]),
    )
    grounded = ground_evidence(
        "Remind me what treatment stages are used at North Plant?",
        plan,
        [hit],
        session_id="current_s2",
        current_turns=[t_old],
        resolved_turns={"t_plant": t_old},
        blocked_events=set(),
        authorized_quotes={("t_plant", 0): [{"turn_id": "t_plant", "event_index": 0, "quote": body}]},
        source_cost=make_synthesis_source_cost(needs_time=False),
        budget=950,
    )
    assert len(grounded.sources) == 1
    payload = source_payload(grounded.sources[0])
    assert "extraction_hint" not in payload
    events = grounded.sources[0].metadata["source_events"]
    assert "\n".join(lines) in [ev["text"].strip() for ev in events]
    assert all("South Plant" not in ev["text"] and "East Plant" not in ev["text"] for ev in events)


def test_coalesce_never_crosses_unauthorized_whitespace_gap():
    text = "First allowed line.\n\nSecond allowed line."
    t_quarantined = Turn(
        turn_id="q1",
        session_id="old_s",
        request_id="r1",
        sequence=1,
        events=[Event(role="user", content=text, occurred_at=datetime(2025, 2, 1, tzinfo=UTC))],
    )
    r1 = {"turn_id": "q1", "event_index": 0, "quote": "First allowed line.", "start": 0, "end": 19}
    r2 = {"turn_id": "q1", "event_index": 0, "quote": "Second allowed line.", "start": 21, "end": 41}
    ev1 = _source_event(t_quarantined, 0, "First allowed line.", 0)
    ev2 = _source_event(t_quarantined, 0, "Second allowed line.", 21)
    allowed_blocked = _allowed_ranges_fn({"q1": t_quarantined}, "current_s", {("q1", 0)}, {("q1", 0): [r1, r2]})
    merged = _coalesce_source_events(
        [ev1, ev2], {"q1": t_quarantined}, "", allowed_by_event=allowed_blocked, single_newline_only=True,
    )
    assert len(merged) == 2


def test_remaining_budget_recloses_known_binding_anchor_but_rejects_unbound_chatter():
    filler_text = "Background project log entry."
    t_filler = Turn(
        turn_id="t_fill",
        session_id="s_cur",
        request_id="r_fill",
        sequence=1,
        events=[Event(role="user", content=filler_text, occurred_at=datetime(2025, 3, 1, 9, 0, tzinfo=UTC))],
    )
    target_sent = "By the way, I calibrated the spectrometer with Dr. Lin during Tuesday's lab shift."
    multi_topic = (
        "Could you format this lengthy table of regional reagent suppliers, purity grades, lead times, and catalog codes into columns for our lab binder? "
        + target_sent
        + " Also, the heavy metal storage cabinet hinges on the third floor are still squeaking loudly whenever we open them in the morning, and the deionized water tap needs a new gasket."
    )
    t_mixed = Turn(
        turn_id="t_mix",
        session_id="s_cur",
        request_id="r_mix",
        sequence=2,
        events=[Event(role="user", content=multi_topic, occurred_at=datetime(2025, 3, 4, 14, 30, tzinfo=UTC))],
    )
    h_fill = Hit(
        content=filler_text,
        score=0.99,
        source_file="[memory:m_fill]",
        chunk_id="m_fill:1",
        metadata={
            "memory_id": "m_fill",
            "origin": "compressed_memory",
            "subject": "user",
            "predicate": "project_log",
            "value": "background log",
            "retrieval_channel_ranks": {"vector": 1},
            "evidence": [{"turn_id": "t_fill", "event_index": 0, "quote": filler_text}],
        },
    )
    h_bound = Hit(
        content="User calibrated the spectrometer with Dr. Lin during Tuesday's lab shift.",
        score=0.92,
        source_file="[memory:m_spec]",
        chunk_id="m_spec:1",
        metadata={
            "memory_id": "m_spec",
            "origin": "compressed_memory",
            "subject": "user",
            "predicate": "instrument_calibration",
            "value": "spectrometer with Dr. Lin",
            "retrieval_channel_ranks": {"vector": 2},
            "evidence": [{"turn_id": "t_mix", "event_index": 0, "quote": target_sent}],
        },
    )
    plan_bound = QueryPlan(
        query_type="fact",
        required_info=["project log", "spectrometer calibration partner"],
        answer_contract=AnswerContract(outputs=[
            AnswerOutput(
                output_id="o0",
                question_span="project log",
                operator="direct",
                subjects=["user"],
                relation="project_log",
                retrieval_relations=[("user", "project_log")],
            ),
            AnswerOutput(
                output_id="o1",
                question_span="who calibrated the spectrometer with me",
                operator="direct",
                subjects=["user"],
                relation="instrument_calibration",
                retrieval_relations=[("user", "instrument_calibration")],
            ),
        ]),
    )
    # Measure full cost of h_fill alone + partial target so budget admits h_fill + reclosed h_bound, not full t_mix.
    syn_cost = make_synthesis_source_cost(needs_time=True)
    g_fill_only = ground_evidence(
        "What is in the project log and who calibrated the spectrometer with me?",
        plan_bound,
        [h_fill],
        session_id="s_cur",
        current_turns=[t_filler],
        resolved_turns={"t_fill": t_filler},
        blocked_events=set(),
        source_cost=syn_cost,
        budget=5000,
    )
    g_both_full = ground_evidence(
        "What is in the project log and who calibrated the spectrometer with me?",
        plan_bound,
        [h_fill, h_bound],
        session_id="s_cur",
        current_turns=[t_filler, t_mixed],
        resolved_turns={"t_fill": t_filler, "t_mix": t_mixed},
        blocked_events=set(),
        source_cost=syn_cost,
        budget=5000,
    )
    assert g_both_full.trace.context_serialized_chars > g_fill_only.trace.context_serialized_chars + 450
    tight_budget = g_fill_only.trace.context_serialized_chars + 430
    g_rescued = ground_evidence(
        "What is in the project log and who calibrated the spectrometer with me?",
        plan_bound,
        [h_fill, h_bound],
        session_id="s_cur",
        current_turns=[t_filler, t_mixed],
        resolved_turns={"t_fill": t_filler, "t_mix": t_mixed},
        blocked_events=set(),
        source_cost=syn_cost,
        budget=tight_budget,
    )
    assert len(g_rescued.sources) == 2
    partial_src = g_rescued.sources[1]
    assert partial_src.metadata.get("reading_unit_partial") is True
    assert partial_src.metadata["source_events"][0]["text"] == target_sent
    assert partial_src.metadata["source_events"][0]["occurred_at"] == "2025-03-04T14:30:00+00:00"

    # When the second memory has NO plan binding / marginal coverage gain, it is NOT force-shrunk into spare budget.
    plan_unbound = QueryPlan(
        query_type="fact",
        required_info=["project log"],
        answer_contract=AnswerContract(outputs=[
            AnswerOutput(
                output_id="o0",
                question_span="project log",
                operator="direct",
                subjects=["user"],
                relation="project_log",
                retrieval_relations=[("user", "project_log")],
            ),
        ]),
    )
    h_unbound = deepcopy(h_bound)
    h_unbound.metadata["predicate"] = "unrelated_note"
    g_unbound = ground_evidence(
        "What is in the background project log?",
        plan_unbound,
        [h_fill, h_unbound],
        session_id="s_cur",
        current_turns=[t_filler, t_mixed],
        resolved_turns={"t_fill": t_filler, "t_mix": t_mixed},
        blocked_events=set(),
        source_cost=syn_cost,
        budget=tight_budget,
    )
    assert len(g_unbound.sources) == 1
