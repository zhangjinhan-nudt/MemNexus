"""Deterministic unit tests for DeftMem-v2 core (0 API calls)."""
from __future__ import annotations

from pathlib import Path

from experiments.deftmem_v2.llm_client import salvage_memory_list
from experiments.deftmem_v2.models import Turn
from experiments.deftmem_v2.reader import build_reader_prompt, execute_deterministic_calc
from experiments.deftmem_v2.store import DeftMemStore
from experiments.deftmem_v2.writer import split_into_windows


def test_reader_recovers_only_complete_objects_with_redundant_closers():
    from dataclasses import replace
    from experiments.deftmem_v2.models import MemoryItem, QuoteAnchor, RetrievedMemory
    from experiments.deftmem_v2.reader import DeftMemReader

    class Store:
        def retrieve(self, *args, **kwargs):
            quote = QuoteAnchor("S1:T1", "Lee", "user", "2024-03-04", "I paid $15.")
            return [RetrievedMemory(MemoryItem("id1", "episode", quote.quote, quotes=[quote]), 1.0, "M1")]

    def answer(raw, reason="stop"):
        class Client:
            def chat(self, **kwargs):
                return raw, dict(prompt_tokens=12, completion_tokens=10, latency_s=0.0, finish_reason=reason)

        return DeftMemReader(Store(), Client()).answer("What did Lee pay?", model="offline")

    clean = '{"reasoning":"literal }","answer":"$15","evidence_ids":["M1","M9"]}'
    valid = answer(clean)
    assert valid.answer == "$15" and valid.evidence_ids == ["M1"] and not valid.tech_error
    for suffix in ("}", " \n}\t]}"):
        assert answer(clean + suffix) == replace(valid, raw_reply=clean + suffix)
    assert answer(clean + "}", reason="length").tech_error
    for bad in (clean[:-1], clean + clean, clean + "} text", '[{"answer":"$15"}]',
                '{"answer":"x","answer":"y"}}', '{"reasoning":{"answer":"x"}}}',
                '{"answer":" "}}', '{"answer":"unfinished}}'):
        result = answer(bad)
        assert result.tech_error and not result.answer and not result.calc_applied


def test_pilot_client_preserves_truncation_signal(monkeypatch):
    import httpx
    from experiments.deftmem_v2 import llm_client

    def respond(request):
        choice = {"message": {"content": '{"answer":"$15"}}'}, "finish_reason": "length"}
        return httpx.Response(200, json={"choices": [choice], "usage": {"completion_tokens": 10}})

    monkeypatch.setattr(llm_client, "load_account", lambda _: ("https://offline.invalid", "test"))
    mock = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(llm_client.httpx, "Client", lambda **kwargs: mock)
    client = llm_client.MeteredLLMClient(account_id="offline")
    try:
        raw, meta = client.chat(model="offline", messages=[], max_tokens=10, retries=1)
        assert raw == '{"answer":"$15"}}'
        assert meta["finish_reason"] == "length"
    finally:
        client.close()


def test_compact_quote_pointer_preserves_amount_and_attribution(monkeypatch):
    from dataclasses import replace
    from experiments.deftmem_v2 import store
    from experiments.deftmem_v2.models import MemoryItem, QuoteAnchor, RetrievedMemory, format_memories_for_reader

    def card(slot, ref, who, text):
        q = QuoteAnchor(ref, who, "user", "2024-01-01", text)
        m = MemoryItem(slot, "episode", slot, turn_refs=[ref], quotes=[q])
        return RetrievedMemory(m, 1.0, slot)
    a = card("M1", "S1:T1", "Pat", "Yesterday I paid $12 for a table.")
    b = card("M2", "S1:T1", "Pat", "I paid $12")
    c = card("M3", "S2:T1", "Pat", "I paid $8")
    wrong_speaker = card("M4", "S1:T1", "Lee", "I paid $12")
    another_turn = card("M5", "S1:T2", "Pat", "I paid $12")
    subset = [a,b,c,wrong_speaker,another_turn]
    monkeypatch.setattr(store, "context_tokens", len)
    kept = store.compact_evidence(subset, subset, 4000)
    text = format_memories_for_reader(kept)
    assert text.count("Quote: M1.Q1[10:20]") == 1
    assert 'Lee/user): "I paid $12"' in text and text.count('Pat/user): "I paid $12"') == 1
    assert kept[1].item.quotes == b.item.quotes and not a.compact_quotes
    result, _ = execute_deterministic_calc(
        {"op":"sum","unit":"$","items":[{"id":"M2","val":"12"},{"id":"M3","val":"8"}]},
        {x.display_id:x for x in kept}, draft="$20", cited_ids=["M2","M3"])
    assert result == "$20"
    true_clone = replace(a,display_id="M6",item=replace(a.item,memory_id="clone"))
    changed_role = replace(true_clone,display_id="M7",item=replace(true_clone.item,statement="Pat borrowed from Lee."))
    swapped_role = replace(true_clone,display_id="M8",item=replace(true_clone.item,statement="Lee borrowed from Pat."))
    historical = replace(true_clone,display_id="M9",prior_versions=[a.item])
    xs = [a,true_clone,changed_role,swapped_role,historical]
    assert [x.display_id for x in store.compact_evidence(xs,xs,10000)] == ["M1","M7","M8","M9"]


def test_verified_ellipsis_uses_order_and_literal_precedence():
    from experiments.deftmem_v2.store import matches_source
    text = "First remark. A qualifying clause. Last remark."
    assert matches_source("First remark. […] Last remark.", text)
    assert not matches_source("Last remark. […] First remark.", text)
    assert not matches_source("First […] remark.", text)
    assert not matches_source("abc […] bc", "abcdef")
    assert not matches_source("one […] missing", "one two")
    assert matches_source("one […] two", "one […] two")
    turn = Turn("S",1,"D1","Pat","user","2023-01-01",text)
    quote = "First remark. […] Last remark."
    assert DeftMemStore._extract_best_quote(None, turn, quote) == quote


def test_pointer_keeps_literal_if_two_positions_match():
    from experiments.deftmem_v2.models import MemoryItem, QuoteAnchor, RetrievedMemory, format_memories_for_reader
    from dataclasses import replace

    long = QuoteAnchor("S1:T1","A","user","2023-01-01","Lee paid $20. Sam paid $20.")
    short = replace(long,quote="paid $20")
    a = MemoryItem("a","episode","Two payments",turn_refs=[long.turn_ref],quotes=[long])
    b = MemoryItem("b","episode","One payment",turn_refs=[short.turn_ref],quotes=[short])
    packet = [RetrievedMemory(a,1.0,"M1",compact_quotes=True),RetrievedMemory(b,0.9,"M2",compact_quotes=True)]
    text = format_memories_for_reader(packet)
    assert "Quote: M1.Q1" not in text and '): "paid $20"' in text


def test_question_date_line_calendar_precision():
    from experiments.deftmem_v2.reader import question_date_line

    assert question_date_line(None) == question_date_line("") == ""
    assert question_date_line("2023-02-30") == "Question Date (as_of): 2023-02-30\n"
    line = question_date_line("2023/04/22 (Sat) 08:01")
    assert line.startswith("Question Date (as_of): 2023/04/22 (Sat) 08:01 (Saturday; yesterday=2023-04-21 Friday;")
    assert "Sat=2023-04-15,Sun=2023-04-16" in line
    assert "prev week=2023-04-10..2023-04-16" in line
    assert "yesterday=2024-02-29 Thursday" in question_date_line("2024-03-01")
    assert "prev week=2023-12-25..2023-12-31" in question_date_line("2024-01-01")


def test_reader_uses_public_budgeted_material(tmp_path, monkeypatch):
    from experiments.deftmem_v2 import store as store_module
    from experiments.deftmem_v2.reader import DeftMemReader, format_memories_for_reader

    monkeypatch.setattr(store_module, "context_tokens", len)
    store = DeftMemStore(tmp_path / "calendar-retrieval.sqlite")
    try:
        for day in (21, 22):
            stamp = f"2023-07-{day}"
            session = f"S{day}"
            turn = Turn(session, 1, f"D{day}", "Gina", "participant", stamp, "I attended a dance class.")
            store.add_turns([turn])
            store.commit_candidate(kind="episode", statement="Gina attended dance class.", keywords=["dance"],
                                   entities=["Gina"], event_time=stamp, state_key=None, turn_refs=[turn.ref],
                                   raw_quotes=[{"turn_ref": turn.ref, "quote": turn.text}], supersedes_id=None,
                                   session_id=session, created_at=stamp)
        query = "What did Gina do last Friday?"
        options = dict(as_of="2023-07-23", context_cap=230)
        cards = store.retrieve(query, **options)
        material = format_memories_for_reader(cards)
        assert cards[0].item.event_time == "2023-07-21"
        assert "Gina/participant" in material and len(material) <= options["context_cap"]

        class CheckRequest:
            calls = 0
            def chat(self, **kwargs):
                self.calls += 1
                assert kwargs["messages"][-1]["content"] == build_reader_prompt(query, cards, as_of=options["as_of"])
                return '{"answer":"dance class","evidence_ids":["M1"]}', dict(prompt_tokens=0, completion_tokens=0, latency_s=0)

        client = CheckRequest()
        answer = DeftMemReader(store, client).answer(query, model="offline", **options)
        assert client.calls == 1 and answer.evidence_ids == ["M1"]
        assert store.retrieve(query, context_cap=0) == []
    finally:
        store.close()


def test_state_versioning_and_plan_guard(tmp_path: Path) -> None:
    store = DeftMemStore(tmp_path / "test.db", embedder=None)
    store.add_turns(
        [
            Turn("S1", 1, "D1:1", "user", "user", "2023-05-20", "I usually code for about one hour a day."),
            Turn("S2", 1, "D2:1", "user", "user", "2023-05-29", "I've been coding for about two hours a day now."),
            Turn("S3", 1, "D3:1", "user", "user", "2023-06-01", "I live in Boston."),
            Turn("S4", 1, "D4:1", "user", "user", "2023-06-05", "I'm planning to move to Austin next year."),
        ]
    )
    m1 = store.commit_candidate(
        kind="state", statement="User codes about one hour per day.", keywords=["code", "hour"],
        entities=["user"], event_time=None, state_key="user:coding_hours", turn_refs=["S1:T1"],
        raw_quotes=[{"turn_ref": "S1:T1", "quote": "code for about one hour a day"}],
        supersedes_id=None, session_id="S1", created_at="2023-05-20",
    )
    assert m1 is not None
    m2 = store.commit_candidate(
        kind="state", statement="User currently codes about two hours per day.", keywords=["code", "hours"],
        entities=["user"], event_time=None, state_key="user:coding_hours", turn_refs=["S2:T1"],
        raw_quotes=[{"turn_ref": "S2:T1", "quote": "coding for about two hours a day now"}],
        supersedes_id=m1.memory_id, session_id="S2", created_at="2023-05-29",
    )
    assert m2 is not None and m2.version == 2 and m2.supersedes_id == m1.memory_id
    assert store.get_memory(m1.memory_id).status == "active"

    # Hitting either v1 or v2 deterministically resolves top item to active head m2 and attaches v1 in prior_versions
    cur = store.retrieve("How long do I code every day now?", top_k=5, enable_versioning=True)
    cur_ids = [r.item.memory_id for r in cur]
    assert m2.memory_id in cur_ids and m1.memory_id in cur_ids
    m2_hit = next(r for r in cur if r.item.memory_id == m2.memory_id)
    assert [p.memory_id for p in m2_hit.prior_versions] == [m1.memory_id]

    # Plan modality must NEVER supersede current state
    loc1 = store.commit_candidate(
        kind="state", statement="User lives in Boston.", keywords=["Boston", "live"],
        entities=["Boston"], event_time=None, state_key="user:city", turn_refs=["S3:T1"],
        raw_quotes=[{"turn_ref": "S3:T1", "quote": "I live in Boston."}],
        supersedes_id=None, session_id="S3", created_at="2023-06-01",
    )
    loc2 = store.commit_candidate(
        kind="state", statement="User is planning to move to Austin next year.", keywords=["Austin", "move"],
        entities=["Austin"], event_time=None, state_key="user:city", turn_refs=["S4:T1"],
        raw_quotes=[{"turn_ref": "S4:T1", "quote": "planning to move to Austin next year"}],
        supersedes_id=loc1.memory_id, session_id="S4", created_at="2023-06-05",
    )
    assert loc2 is not None and loc2.supersedes_id is None
    assert store.get_memory(loc1.memory_id).status == "active"
    store.close()


def test_deterministic_sum_count_datediff_and_safety(tmp_path: Path) -> None:
    store = DeftMemStore(tmp_path / "calc.db", embedder=None)
    store.add_turns(
        [
            Turn("S1", 1, "D1:1", "user", "user", "2023-01-10", "I started reading The Nightingale today."),
            Turn("S2", 1, "D2:1", "user", "user", "2023-01-31", "I finished reading The Nightingale today!"),
            Turn("S3", 1, "D3:1", "user", "user", "2023-02-10", "I took a 10-day social media break."),
            Turn("S4", 1, "D4:1", "user", "user", "2023-02-20", "Earlier I took a week-long social media break."),
            Turn("S5", 1, "D5:1", "user", "user", "2023-03-01", "I bought a Gucci handbag for $1,200 and leather boots for $500."),
        ]
    )
    m_s1 = store.commit_candidate(
        kind="episode", statement="User started reading The Nightingale on 2023-01-10.",
        keywords=["Nightingale", "started"], entities=["The Nightingale"], event_time="2023-01-10",
        state_key=None, turn_refs=["S1:T1"], raw_quotes=[{"turn_ref": "S1:T1", "quote": "started reading The Nightingale today"}],
        supersedes_id=None, session_id="S1", created_at="2023-01-10",
    )
    m_s2 = store.commit_candidate(
        kind="episode", statement="User finished reading The Nightingale on 2023-01-31.",
        keywords=["Nightingale", "finished"], entities=["The Nightingale"], event_time="2023-01-31",
        state_key=None, turn_refs=["S2:T1"], raw_quotes=[{"turn_ref": "S2:T1", "quote": "finished reading The Nightingale today"}],
        supersedes_id=None, session_id="S2", created_at="2023-01-31",
    )
    m_b1 = store.commit_candidate(
        kind="episode", statement="User took a 10-day social media break.",
        keywords=["social media", "break", "10-day"], entities=[], event_time=None,
        state_key=None, turn_refs=["S3:T1"], raw_quotes=[{"turn_ref": "S3:T1", "quote": "10-day social media break"}],
        supersedes_id=None, session_id="S3", created_at="2023-02-10",
    )
    m_b2 = store.commit_candidate(
        kind="episode", statement="User took a week-long social media break.",
        keywords=["social media", "break", "week-long"], entities=[], event_time=None,
        state_key=None, turn_refs=["S4:T1"], raw_quotes=[{"turn_ref": "S4:T1", "quote": "week-long social media break"}],
        supersedes_id=None, session_id="S4", created_at="2023-02-20",
    )
    m_shop = store.commit_candidate(
        kind="episode", statement="User bought a Gucci handbag ($1,200) and leather boots ($500).",
        keywords=["Gucci", "boots", "1200", "500"], entities=["Gucci"], event_time=None,
        state_key=None, turn_refs=["S5:T1"], raw_quotes=[{"turn_ref": "S5:T1", "quote": "Gucci handbag for $1,200 and leather boots for $500"}],
        supersedes_id=None, session_id="S5", created_at="2023-03-01",
    )

    retrieved = store.retrieve("social media break Nightingale handbag", top_k=10)
    by_id = {r.display_id: r for r in retrieved}
    id_of = {r.item.memory_id: r.display_id for r in retrieved}

    # Prompt head length must be tiny (<= 1,650 chars without memory content — >87% shorter than 12,706)
    empty_head = build_reader_prompt("Q?", [], as_of="2023-05-01")
    assert len(empty_head) < 1650

    # Per-utterance 'today' anchoring -> 21 days
    out, _ = execute_deterministic_calc(
        {"op": "date_diff", "unit": "days", "start": {"id": id_of[m_s1.memory_id], "date": "today"}, "end": {"id": id_of[m_s2.memory_id], "date": "today"}},
        by_id,
    )
    assert out == "21 days"

    # Word-number 'week-long' + 10 -> 17 days
    out2, _ = execute_deterministic_calc(
        {"op": "sum", "unit": "days", "items": [{"id": id_of[m_b1.memory_id], "val": "10"}, {"id": id_of[m_b2.memory_id], "val": "week-long"}]},
        by_id,
    )
    assert out2 == "17 days"

    # Currency sum -> $1,700
    out3, _ = execute_deterministic_calc(
        {"op": "sum", "unit": "$", "items": [{"id": id_of[m_shop.memory_id], "val": "1200"}, {"id": id_of[m_shop.memory_id], "val": "500"}]},
        by_id,
    )
    assert out3 == "$1,700"

    # Ungrounded hallucinated operand (9999 not in memory) MUST be rejected
    out_bad, _ = execute_deterministic_calc(
        {"op": "sum", "unit": "$", "items": [{"id": id_of[m_shop.memory_id], "val": "9999"}, {"id": id_of[m_shop.memory_id], "val": "500"}]},
        by_id,
    )
    assert out_bad is None
    store.close()


def test_truncated_json_salvage_and_char_windowing() -> None:
    truncated = '''```json
{
  "memories": [
    {"kind": "episode", "statement": "Fact one.", "turn_refs": ["S1:T1"]},
    {"kind": "state", "statement": "Fact two.", "turn_refs": ["S1:T2"]},
    {"kind": "episode", "statement": "Truncated mid-str'''
    items = salvage_memory_list(truncated)
    assert len(items) == 2
    assert items[0]["statement"] == "Fact one."
    assert items[1]["statement"] == "Fact two."

    # Dense 1,600-char turns must split into compact 2-turn windows instead of 12-turn monster windows
    long_turns = [
        Turn("S1", i, f"D1:{i}", "user" if i % 2 else "assistant", "user" if i % 2 else "assistant", "2023-05-01", "x" * 1600)
        for i in range(1, 9)
    ]
    wins = split_into_windows(long_turns, max_turns=10, max_chars=3600, overlap_turns=2)
    assert all(len(w) <= 3 for w in wins)
    covered = {t.ref for w in wins for t in w}
    assert len(covered) == 8
