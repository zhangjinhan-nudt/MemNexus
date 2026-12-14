"""A tiny local demonstration using a pre-interpreted memory and lexical retrieval."""
from contextlib import closing

from .models import Turn, format_memories_for_reader
from .store import DeftMemStore


def main():
    turn = Turn("visit", 1, "1", "Lee", "user", "2024-03-02", "I visited the ceramics studio on Saturday.")
    with closing(DeftMemStore(":memory:")) as db:
        db.add_turns([turn])
        db.commit_candidate(
            kind="episode", statement="Lee visited the ceramics studio.", turn_refs=[turn.ref],
            raw_quotes=[dict(turn_ref=turn.ref, quote=turn.text)], keywords=["ceramics"],
            entities=["Lee"], event_time=turn.occurred_at, state_key=None,
            session_id=turn.session_id, created_at=turn.occurred_at, supersedes_id=None,
        )
        cards = db.retrieve("Where did Lee go?", use_local_context=False)
        print(format_memories_for_reader(cards))


if __name__ == "__main__":
    main()
