"""Synthesis errors retain the evidence that the answer model actually saw."""
import asyncio
import json

import pytest

from agent_memory.models import Candidate, Event, Evidence, Hit, QueryPlan, Scope, SearchResponse, TurnInput
from agent_memory.runtime import MemoryRuntime
from agent_memory.settings import Settings


def test_failure_diagnostics_are_request_owned_and_persistable(tmp_path, monkeypatch):
    class Reader:
        async def synthesize(self, question, plan, sources, **kwargs):
            raise ValueError("offline rejected output")

    async def run():
        service = MemoryRuntime(Settings(db_path=tmp_path / "memory.db", maintenance_interval=0), model=Reader())
        scope = Scope(tenant_id="test", owner_id="failure-audit")
        try:
            session = service.store.create_session(scope)
            text = "The lantern is sealed with clear varnish."
            turn = service.store.append_turn(scope, session.session_id, TurnInput(request_id="source",
                events=[Event(role="user", speaker="Ari", content=text)]))
            memory = service.store.add_candidates(scope, session.session_id, [Candidate(
                subject="lantern", predicate="sealant", value="clear varnish", content=text,
                evidence=[Evidence(turn_id=turn.turn_id, event_index=0, quote=text)])])[0]
            hit = Hit(content=text, score=1, source_file="memory", chunk_id=memory.memory_id,
                      metadata={**memory.source_metadata(), "retrieval_rank": 1})

            async def search(*args, **kwargs):
                return SearchResponse(results=[hit], candidates=[hit],
                    plan=QueryPlan(required_info=["lantern sealant"]), mode="hybrid",
                    candidate_count=1, selected_k=1, context_tokens=20)

            monkeypatch.setattr(service.retriever, "search", search)
            with pytest.raises(ValueError, match="offline rejected output") as captured:
                await service.answer(scope, session.session_id, "What seals the lantern?", prepare=False)
            detail = captured.value.answer_diagnostics
            assert detail["retrieval_count"] >= 1
            assert any(text in e["text"] for h in detail["retrieved_sources"]
                       for e in h["metadata"].get("source_events", []))
            assert detail["runtime_model_calls"]["answer_calls"] == 1
            assert detail["runtime_model_calls"]["errors"] == 1
            assert detail["latency_ms"] > 0
            assert detail["retrieval_ms"] >= 0
            assert detail["generation_ms"] >= 0
            json.dumps(detail)
            assert not hasattr(service, "answer_diagnostics")
        finally:
            await service.close()

    asyncio.run(run())
