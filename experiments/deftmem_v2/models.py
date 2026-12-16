"""Core data models for DeftMem-v2."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class Turn:
    session_id: str
    turn_id: int
    dia_id: str
    speaker: str
    role: str  # "user" | "assistant" | speaker name
    occurred_at: str  # ISO-like date/datetime string
    text: str

    @property
    def ref(self) -> str:
        return f"{self.session_id}:T{self.turn_id}"


@dataclass
class QuoteAnchor:
    turn_ref: str
    speaker: str
    role: str
    occurred_at: str
    quote: str


@dataclass
class MemoryItem:
    memory_id: str
    kind: Literal["episode", "state"]
    statement: str
    keywords: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    event_time: str | None = None
    state_key: str | None = None
    turn_refs: list[str] = field(default_factory=list)
    quotes: list[QuoteAnchor] = field(default_factory=list)
    status: Literal["active", "superseded"] = "active"
    version: int = 1
    supersedes_id: str | None = None
    session_id: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "kind": self.kind,
            "statement": self.statement,
            "keywords": self.keywords,
            "entities": self.entities,
            "event_time": self.event_time,
            "state_key": self.state_key,
            "turn_refs": self.turn_refs,
            "quotes": [
                {
                    "turn_ref": q.turn_ref,
                    "speaker": q.speaker,
                    "role": q.role,
                    "occurred_at": q.occurred_at,
                    "quote": q.quote,
                }
                for q in self.quotes
            ],
            "status": self.status,
            "version": self.version,
            "supersedes_id": self.supersedes_id,
            "session_id": self.session_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryItem":
        return cls(
            memory_id=str(data["memory_id"]),
            kind="state" if data.get("kind") == "state" else "episode",
            statement=str(data["statement"]),
            keywords=list(data.get("keywords") or []),
            entities=list(data.get("entities") or []),
            event_time=data.get("event_time"),
            state_key=data.get("state_key"),
            turn_refs=list(data.get("turn_refs") or []),
            quotes=[
                QuoteAnchor(
                    turn_ref=str(q.get("turn_ref", "")),
                    speaker=str(q.get("speaker", "")),
                    role=str(q.get("role", "")),
                    occurred_at=str(q.get("occurred_at", "")),
                    quote=str(q.get("quote", "")),
                )
                for q in (data.get("quotes") or [])
            ],
            status="superseded" if data.get("status") == "superseded" else "active",
            version=int(data.get("version") or 1),
            supersedes_id=data.get("supersedes_id"),
            session_id=str(data.get("session_id") or ""),
            created_at=str(data.get("created_at") or ""),
        )


@dataclass
class RetrievedMemory:
    item: MemoryItem
    score: float
    display_id: str = ""
    prior_versions: list[MemoryItem] = field(default_factory=list)
    compact_quotes: bool = False
    source_span: tuple[int, int] | None = None  # Exact half-open offsets for a standalone turn quote.


@dataclass
class AnswerResult:
    answer: str
    reasoning: str
    evidence_ids: list[str]
    calc_applied: bool = False
    calc_detail: dict[str, Any] | None = None
    abstained: bool = False
    tech_error: str | None = None
    prompt_chars: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    raw_reply: str = ""


def format_memories_for_reader(
    retrieved: list[RetrievedMemory],
    *,
    enable_quotes: bool = True,
) -> str:
    blocks: list[str] = []
    displayed = {}
    for rm in retrieved:
        m = rm.item
        if enable_quotes and getattr(rm, "source_span", None) is not None:
            q, = m.quotes
            blocks.append(f'[{rm.display_id}] Quote ({q.occurred_at}, {q.speaker}/{q.role}): "{q.quote}"')
            continue
        header = f"[{rm.display_id}] ({m.created_at or 'unknown-date'} | {m.kind}:{m.status.upper()}"
        if m.event_time:
            header += f" | event_time={m.event_time}"
        header += f") {m.statement}"
        lines = [header]
        if enable_quotes and m.quotes:
            for slot, q in enumerate(m.quotes[:2], 1):
                line = f'  Quote ({q.occurred_at}, {q.speaker}/{q.role}): "{q.quote}"'
                if rm.compact_quotes and q.turn_ref and q.quote and q.turn_ref in m.turn_refs:
                    key = (q.turn_ref, q.occurred_at, q.speaker, q.role)
                    anchors = displayed.setdefault(key, [])
                    for card_id, ordinal, text in anchors:
                        start = text.find(q.quote)
                        if start < 0 or text.find(q.quote, start + 1) >= 0:
                            continue
                        pointer = f"  Quote: {card_id}.Q{ordinal}[{start}:{start + len(q.quote)}]"
                        if len(pointer) < len(line):
                            line = pointer
                            break
                    else:
                        anchors.append((rm.display_id, slot, q.quote))
                lines.append(line)
        if rm.prior_versions:
            for pv in rm.prior_versions:
                lines.append(f"  [PRIOR {pv.status.upper()} v{pv.version} ({pv.created_at})]: {pv.statement}")
                if enable_quotes and pv.quotes:
                    q0 = pv.quotes[0]
                    lines.append(f'    Prior Quote ({q0.occurred_at}, {q0.speaker}/{q0.role}): "{q0.quote}"')
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
