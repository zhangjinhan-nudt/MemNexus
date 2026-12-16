"""Exercise S without using model services or benchmark data."""
from contextlib import closing

import numpy as np

from experiments.deftmem_v2.models import MemoryItem, RetrievedMemory, Turn, format_memories_for_reader
from experiments.deftmem_v2.store import DeftMemStore, _semantic_order, context_tokens


def test_midrank_and_stable_ties_preserve_native_ids():
    cards = [RetrievedMemory(MemoryItem(str(i), "episode", "text"), score=0., display_id=f"M{i}")
             for i in range(1, 5)]
    v = np.array([1., 0.])
    embeddings = {"1": -v, "2": v, "3": v}
    assert _semantic_order(cards, v, embeddings) == [cards[1], cards[0], cards[2], cards[3]]
    assert [c.display_id for c in cards] == ["M1", "M2", "M3", "M4"]
    assert _semantic_order(cards, v, {}) == cards
    assert _semantic_order(cards, v, {"1": v, "2": v, "3": v, "4": v}) == cards


def test_one_query_vector_with_calendar_and_native_control():
    class Encoder:
        calls = 0

        def embed(self, texts, *, is_query=False):
            if is_query:
                self.calls += 1
            return np.array([[1., 0.]] * len(texts), dtype=np.float32)

    enc = Encoder()
    with closing(DeftMemStore(":memory:", enc)) as db:
        for i in range(1, 9):
            t = Turn("s", i, str(i), "Lee", "user", "2023-07-21", f"Lee saw bird {i}.")
            db.add_turns([t])
            db.commit_candidate(kind="episode", statement=t.text, turn_refs=[t.ref],
                                raw_quotes=[dict(turn_ref=t.ref, quote=t.text)], keywords=[],
                                entities=["Lee"], event_time=t.occurred_at, state_key=None,
                                session_id="s", created_at=t.occurred_at, supersedes_id=None)
        query = "What did Lee do last Friday?"
        kw = dict(as_of="2023-07-23", context_cap=250, supplement=False)
        base = db.retrieve(query, semantic_attention=False, **kw)
        enc.calls = 0
        focused = db.retrieve(query, **kw)
        assert enc.calls == 1
        assert focused and base
        assert db.retrieve(query, semantic_attention=True, **kw) == focused
        assert context_tokens(format_memories_for_reader(focused)) <= context_tokens(format_memories_for_reader(base)) <= 250
        ids = [int(c.display_id[1:]) for c in focused]
        assert ids == sorted(set(ids))
        for c in focused:
            for q in c.item.quotes:
                assert q.quote in db.get_turn(q.turn_ref).text
        assert db.retrieve(query, context_cap=0) == []
        assert db.retrieve(query, semantic_attention=False, **kw) == base
