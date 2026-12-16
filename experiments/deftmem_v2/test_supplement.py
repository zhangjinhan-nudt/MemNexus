"""Offline contract tests for the Q single-call reader and the B control."""
import json
from contextlib import closing

import httpx
import numpy as np
import pytest

from . import llm_client
from .handoff_spans import structurally_bounded_units
from .models import MemoryItem, QuoteAnchor, RetrievedMemory, Turn, format_memories_for_reader
from .reader import DeftMemReader, build_reader_prompt
from .store import DeftMemStore, context_tokens


class Encoder:
    def __init__(self):
        self.queries = []
        self.docs = []

    def embed(self, texts, *, is_query=False):
        if is_query:
            self.queries.extend(texts)
            return np.array([[1., 0.]] * len(texts), dtype=np.float32)
        self.docs.extend(texts)
        return np.array([[1., 0.] if "garden" in t else [0., 1.] for t in texts], dtype=np.float32)


def source(i, text, speaker="Yan"):
    return Turn("s", i, str(i), speaker, "user", "2025-09-20", text)


def base(turn, quote):
    anchor = QuoteAnchor(turn.ref, turn.speaker, turn.role, turn.occurred_at, quote)
    return RetrievedMemory(MemoryItem("first", "episode", "Prior visit.", quotes=[anchor],
                                      turn_refs=[turn.ref]), 1., "M7")


def test_literal_offsets_distinct_speakers_and_budget():
    enc = Encoder()
    text = "At the garden."
    a = source(1, text)
    b = source(2, text, "Jo")
    cards = [base(a, text)]
    with closing(DeftMemStore(":memory:", enc)) as db:
        db.add_turns([a, b])
        vector = enc.embed(["garden"], is_query=True)[0]
        q = db._supplement("garden", cards, vector)
        assert q[:-1] == cards and q[-1].source_span == (0, len(text))
        assert q[-1].item.turn_refs == [b.ref]
        assert format_memories_for_reader(q) == (format_memories_for_reader(cards) +
            '\n\n[M8] Quote (2025-09-20, Jo/user): "At the garden."')
        size = context_tokens(format_memories_for_reader(q))
        assert db._supplement("garden", cards, vector, context_cap=size) == q
        assert db._supplement("garden", cards, vector, context_cap=size - 1) == cards
        assert db._supplement("garden", q, vector) == q
        assert db._supplement("absent", cards, vector) == cards
        assert not db.get_all_memories()


def test_full_source_and_stable_order():
    a = source(1, "Visit the studio. " * 30 + "The garden has tulips. The garden has figs.")
    with closing(DeftMemStore(":memory:", Encoder())) as db:
        db.add_turns([a])
        q = db._supplement("garden", [base(a, "Visit the studio.")], np.array([1., 0.]))
        lo, hi = q[-1].source_span
        assert lo > 380 and a.text[lo:hi] == "The garden has tulips."
        assert q[-1].item.quotes[0].quote == a.text[lo:hi]


def test_oversize_list_is_skipped_without_clipping():
    a = source(1, "- " + "garden " * 8192 + "\n- We toured a park.")
    with closing(DeftMemStore(":memory:", Encoder())) as db:
        db.add_turns([a])
        cards = [base(a, "garden")]
        q = db._supplement("garden", cards, np.array([1., 0.]))
        assert db.embedder.docs == ["- We toured a park."]
        assert q[-1].item.quotes[0].quote == "- We toured a park."
        assert 0 < context_tokens(format_memories_for_reader(q)) - context_tokens(format_memories_for_reader(cards)) <= 160


@pytest.mark.parametrize("text, expected", [
    ("Hi Dr. K. Lin. Nice trip!", ["Hi Dr. K. Lin.", "Nice trip!"]),
    ("A list:\r\n1. Red. 2. Blue.", ["1. Red.", "2. Blue."]),
    ("- Apples.\r\n  More.\r\n\r\n  Separate.", ["- Apples.\r\n  More.", "Separate."]),
    ("We collected 2. They received 7.", ["We collected 2.", "They received 7."]),
    ("word " * 100 + "later. Welcome!", ["Welcome!"]),
])
def test_literal_boundaries(text, expected):
    assert [text[a:b] for a, b, _, _ in structurally_bounded_units(text, supplement=True)] == expected


def test_default_q_one_query_one_reader_call_and_b_control():
    enc = Encoder()
    with closing(DeftMemStore(":memory:", enc)) as db:
        turns = [source(i, f"Yan visited garden {i}.") for i in range(1, 9)]
        db.add_turns(turns)
        for t in turns:
            db.commit_candidate(kind="episode", statement=t.text, turn_refs=[t.ref],
                                raw_quotes=[dict(turn_ref=t.ref, quote=t.text)], keywords=[],
                                entities=["Yan"], event_time=t.occurred_at, state_key=None,
                                session_id=t.session_id, created_at=t.occurred_at, supersedes_id=None)
        query = "Which garden did Yan visit?"
        b = db.retrieve(query, context_cap=250, supplement=False)
        q = db.retrieve(query, context_cap=250)
        assert q[:-1] == b and q[-1].source_span and context_tokens(format_memories_for_reader(q)) <= 250
        assert db.retrieve(query, context_cap=0) == []
        assert db.retrieve(query, context_cap=250, supplement=False) == b

        class Client:
            calls = 0

            def chat(self, **kwargs):
                self.calls += 1
                assert kwargs["messages"][1]["content"] == build_reader_prompt(query, q)
                return json.dumps(dict(answer="A garden.", evidence_ids=[q[-1].display_id])), dict(
                    prompt_tokens=100, completion_tokens=10, latency_s=0., finish_reason="stop")

        client = Client()
        enc.queries.clear()
        answer = DeftMemReader(db, client).answer(query, model="offline", context_cap=250)
        assert enc.queries == [query] and client.calls == 1
        assert answer.evidence_ids == [q[-1].display_id]


@pytest.mark.parametrize("model", ["deepseek-v4.1-flash", "qwen3.5-flash-2026-02-23"])
def test_frozen_thinking_request_does_not_silently_change_on_error(monkeypatch, model):
    bodies = []

    def respond(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(400)

    monkeypatch.setattr(llm_client, "load_account", lambda _: ("https://offline.invalid", "test"))
    mock = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(llm_client.httpx, "Client", lambda **kwargs: mock)
    with closing(llm_client.MeteredLLMClient(account_id="offline")) as client:
        with pytest.raises(RuntimeError):
            client.chat(model=model, messages=[], retries=1, max_tokens=700)
    assert bodies == [dict(model=model, messages=[], temperature=0., max_tokens=700, enable_thinking=False)]
