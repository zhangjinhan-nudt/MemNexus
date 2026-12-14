"""Session-aware memory writer with character-budgeted windowing, SimpleMem-style disambiguation, multi-turn provenance, and truncated-JSON salvage."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from .llm_client import MeteredLLMClient, salvage_memory_list
from .models import MemoryItem, Turn
from .store import DeftMemStore

WRITER_SYSTEM = (
    "You extract clean, self-contained memory entries from dialogue windows. "
    "Output valid JSON only (a JSON object with key 'memories' containing a list)."
)


def _format_window(turns: list[Turn]) -> str:
    lines = []
    for t in turns:
        text = t.text.strip()
        lines.append(f"[{t.ref} | {t.occurred_at} | {t.speaker} ({t.role})]: {text}")
    return "\n".join(lines)


def _format_active_states(states: list[MemoryItem]) -> str:
    if not states:
        return "(none)"
    return "\n".join(f"- {s.memory_id}: {s.statement}" for s in states)


def split_into_windows(
    turns: list[Turn],
    *,
    max_turns: int = 10,
    max_chars: int = 3600,
    overlap_turns: int = 2,
) -> list[list[Turn]]:
    """Split session turns by BOTH turn count and character budget so dense turns never overflow output tokens."""
    if not turns:
        return []
    windows: list[list[Turn]] = []
    if max_chars <= 60 or max_turns < 1:
        raise ValueError("window too small")
    pieces = []
    limit = max_chars - 60
    for turn in turns:
        rest = turn.text
        while len(rest) > limit:
            cut = rest.rfind("\n", 0, limit) + 1 or rest.rfind(" ", 0, limit) + 1 or limit
            pieces.append(replace(turn, text=rest[:cut]))
            rest = rest[cut:]
        pieces.append(replace(turn, text=rest))
    turns = pieces
    n = len(turns)
    start = 0
    while start < n:
        end = start
        chars = 0
        while end < n and (end - start) < max_turns:
            t_len = len(turns[end].text) + 60
            # Always include at least 2 turns (e.g. user + assistant pair) if available
            if end > start and (chars + t_len) > max_chars:
                break
            chars += t_len
            end += 1
        if end == start:
            end = start + 1
        windows.append(turns[start:end])
        if end >= n:
            break
        span = end - start
        ov = min(overlap_turns, max(0, span - 1))
        # On dense 2-turn windows, use 1-turn overlap only if total chars stay light; otherwise advance cleanly
        if span <= 2 and chars > 2400:
            ov = 0
        start = end - ov
    return windows


def build_write_prompt(turns: list[Turn], active_states: list[MemoryItem]) -> str:
    return f"""Extract all concrete, reusable facts, events, preferences, plans, and assistant recommendations from the dialogue window below.

[Currently Active States (for update linking only)]
{_format_active_states(active_states)}

[Dialogue Window]
{_format_window(turns)}

[Rules]
1. High-Signal Personal & Episodic Coverage (Semantic Density Gate): Extract EVERY concrete fact about the speakers/user — all personal events, activities, dates, birthdays, book/movie/song/product titles, hobbies, locations, numbers, amounts, durations, plans, preferences, and specific named recommendations/lists given by the assistant. SKIP generic encyclopedic explanations, riddles/puzzles, coding/math tutorials, or generic boilerplate paragraphs that contain no personal facts or specific named recommendations (return `{{"memories": []}}` if a window is purely generic tutorial/riddle).
2. Self-contained statement: Replace pronouns (he/she/it/this/that/these) with explicit names/objects and convert relative dates (yesterday, today, last year, next month) to absolute dates/years using the turn's timestamp when clear.
3. Preserve modality & uncertainty: Keep "about", "maybe", "planning to", "considering". NEVER turn a plan or suggestion into a completed fact.
4. Classify `kind`:
   - "state": ongoing user preferences, habits, rules, allergies, locations, jobs, relationships, owned items, or current status.
   - "episode": one-off events, purchases, trips, expenses, activities, timelines, or assistant lists/recommendations (keep speaker role accurate; do not turn assistant advice into user preference).
5. Strict State Updates (`supersedes_id`): ONLY set `supersedes_id` when a new "state" is MUTUALLY EXCLUSIVE with and explicitly replaces an existing active state above (e.g., "codes 2 hrs/day now" replaces "codes 1 hr/day"; "moved to Seattle" replaces "lives in Boston"). NEVER supersede additive details, elaborations, or compatible interests (e.g., "kids love dinosaurs" does NOT replace "kids love nature"!). Otherwise null.
6. Provenance: Cite 1-3 `turn_refs` from the window. If a speaker refers to items listed in a preceding turn (e.g. "I'll check out these platforms"), cite BOTH turns! Include a short verbatim `quote` substring (<= 140 chars) from each cited turn.

Return ONLY valid JSON:
{{
  "memories": [
    {{
      "kind": "episode" | "state",
      "statement": "Concise unambiguous self-contained fact",
      "keywords": ["kw1", "kw2"],
      "entities": ["entity1"],
      "event_time": "YYYY-MM-DD or descriptive anchored time or null",
      "state_key": "short canonical key if state else null",
      "supersedes_id": "m_xxx or null",
      "turn_refs": ["S1:T1"],
      "quotes": [{{"turn_ref": "S1:T1", "quote": "exact short substring"}}]
    }}
  ]
}}"""


def _relink(raw: dict, window: list[Turn]) -> dict | None:
    """Resolve invalid identifiers only by unambiguous, local verbatim evidence."""
    refs, quotes = raw.get("turn_refs"), raw.get("quotes")
    if (not isinstance(refs, list) or not refs or raw.get("supersedes_id")
            or not all(isinstance(r, str) and r.strip() for r in refs)
            or len(set(refs)) != len(refs) or not isinstance(quotes, list)
            or len(quotes) != len(refs) or len({t.session_id for t in window}) != 1):
        return None
    valid = {t.ref for t in window}
    targets = {}
    for q in quotes:
        if not isinstance(q, dict):
            return None
        ref, text = q.get("turn_ref"), q.get("quote")
        if ref not in refs or ref in targets or not isinstance(text, str) or not text.strip():
            return None
        matches = [t for t in window if text in t.text]
        if len(matches) != 1:
            return None
        turn = matches[0]
        if ref in valid and ref != turn.ref:
            return None
        if any(k in q and q[k] != getattr(turn, k) for k in ("speaker", "role", "occurred_at")):
            return None
        # A word fragment inside another word cannot by itself identify a source.
        start = turn.text.index(text)
        end = start + len(text)
        if ((start and turn.text[start-1].isalnum() and text[0].isalnum())
                or (end < len(turn.text) and turn.text[end].isalnum() and text[-1].isalnum())):
            return None
        targets[ref] = turn.ref
    if len(set(targets.values())) != len(refs):
        return None
    return dict(raw, turn_refs=[targets[r] for r in refs],
                quotes=[dict(q, turn_ref=targets[q["turn_ref"]]) for q in quotes])


class DeftMemWriter:
    def __init__(
        self,
        store: DeftMemStore,
        llm: MeteredLLMClient,
        *,
        model: str = "qwen3.5-flash-2026-02-23",
        window_size: int = 10,
        max_window_chars: int = 3600,
        overlap: int = 2,
    ) -> None:
        self.store = store
        self.llm = llm
        self.model = model
        self.window_size = window_size
        self.max_window_chars = max_window_chars
        self.overlap = overlap
        self.windows_total = 0
        self.windows_failed = 0
        self.windows_salvaged = 0
        self.candidates_committed = 0
        self.candidates_skipped = 0
        self.candidates_relinked = 0
        self.relinks_resolved = 0

    def ingest_session(self, turns: list[Turn]) -> list[MemoryItem]:
        """Store raw turns and extract memories in character-budgeted session windows."""
        if not turns:
            return []
        self.store.add_turns(turns)
        session_id = turns[0].session_id
        windows = split_into_windows(
            turns,
            max_turns=self.window_size,
            max_chars=self.max_window_chars,
            overlap_turns=self.overlap,
        )

        created: list[MemoryItem] = []
        pending = []
        for w in windows:
            self.windows_total += 1
            active_states = self.store.get_active_states(limit=20)
            prompt = build_write_prompt(w, active_states)
            try:
                reply, meta = self.llm.chat(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": WRITER_SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                    stage="write",
                    max_tokens=4096,
                    temperature=0.0,
                )
                raw_items = salvage_memory_list(reply)
                if meta.get("completion_tokens", 0) >= 4000:
                    self.windows_salvaged += 1
            except Exception:
                self.windows_failed += 1
                continue

            valid = {t.ref for t in w}
            for raw in raw_items:
                if not isinstance(raw, dict):
                    self.candidates_skipped += 1
                    continue
                refs = raw.get("turn_refs")
                if not isinstance(refs, list) or not all(isinstance(r, str) and r in valid for r in refs):
                    resolved = _relink(raw, w)
                    if resolved is None:
                        self.candidates_skipped += 1
                    else:
                        self.relinks_resolved += 1
                        pending.append((resolved, w[-1].occurred_at))
                    continue
                self._commit(raw, session_id, w[-1].occurred_at, created)
        # A later overlapping window can have a native card with richer metadata.
        for raw, created_at in pending:
            self._commit(raw, session_id, created_at, created, recovered=True)
        self.store.ensure_embeddings()
        return created

    def _commit(self, raw, session_id, created_at, created, *, recovered=False):
        try:
            item = self.store.commit_candidate(
                kind=str(raw.get("kind") or "episode"),
                statement=str(raw.get("statement") or ""),
                keywords=raw.get("keywords") if isinstance(raw.get("keywords"), list) else [],
                entities=raw.get("entities") if isinstance(raw.get("entities"), list) else [],
                event_time=raw.get("event_time"),
                state_key=raw.get("state_key"),
                turn_refs=raw["turn_refs"],
                raw_quotes=raw.get("quotes") if isinstance(raw.get("quotes"), list) else None,
                supersedes_id=raw.get("supersedes_id"),
                session_id=session_id,
                created_at=created_at,
                defer_embedding=True,
                recovered=recovered,
            )
        except Exception:
            self.candidates_skipped += 1
            return
        if item is None:
            self.candidates_skipped += 1
        else:
            created.append(item)
            self.candidates_committed += 1
            self.candidates_relinked += int(recovered)
