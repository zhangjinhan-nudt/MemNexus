"""Lightweight SQLite + Qwen3-Embedding-0.6B store with deterministic state versioning & hybrid retrieval."""
from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import uuid
from dataclasses import replace
from datetime import date, timedelta
from functools import lru_cache
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from .models import MemoryItem, QuoteAnchor, RetrievedMemory, Turn, format_memories_for_reader

EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBED_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
SUPPLEMENT_TOKENS = 160
EMBED_URL = "http://127.0.0.1:8099/v1/embeddings"
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in",
    "on", "at", "for", "with", "about", "by", "from", "as", "into", "like", "through", "after",
    "over", "between", "out", "against", "during", "without", "before", "under", "around",
    "among", "and", "or", "but", "if", "then", "so", "that", "this", "these", "those", "it",
    "its", "i", "me", "my", "you", "your", "we", "our", "they", "their", "he", "she", "his",
    "her", "do", "does", "did", "have", "has", "had", "will", "would", "can", "could", "should",
    "what", "when", "where", "who", "which", "how", "why", "user", "assistant",
}

HISTORY_QUERY_RE = re.compile(
    r"\b(before|previously|used to|formerly|originally|earlier|changed|change|initial|first|old|prior|past|history|evolution)\b",
    re.I,
)
CUMULATIVE_QUERY_RE = re.compile(
    r"\b(how many|total|altogether|sum|in total|all the|combined|list all)\b",
    re.I,
)
PLAN_MODALITY_RE = re.compile(
    r"\b(plan(?:ning|s|ned)? to|thinking (?:of|about)|might|maybe|considering|want(?:s|ed)? to|hope(?:s|d)? to|intend(?:s|ed)? to|going to|will probably|would like to)\b",
    re.I,
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower()) if (len(t) > 1 or t.isdigit()) and t not in STOPWORDS]


@lru_cache(maxsize=1)
def _tokenizer():
    from huggingface_hub import try_to_load_from_cache
    from tokenizers import Tokenizer
    path = try_to_load_from_cache(EMBED_MODEL, "tokenizer.json", revision=EMBED_REVISION)
    if not isinstance(path, str):
        raise FileNotFoundError(f"Missing cached tokenizer for {EMBED_MODEL}@{EMBED_REVISION}")
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def matches_source(quote, text, *, folded=False):
    """Accept literal quotes first, then ordered, unambiguous source fragments."""
    if not quote:
        return False
    if quote in text or (folded and quote in " ".join(text.split())):
        return True
    parts = quote.split(" […] ")
    if len(parts) < 2:
        return False
    previous_end = -1
    for part in parts:
        start = text.find(part)
        if not part or start <= previous_end or text.find(part, start + 1) >= 0:
            return False
        previous_end = start + len(part)
    return True


def context_tokens(text):
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


def time_interval(query, as_of):
    if not as_of:
        return None
    try:
        anchor = date.fromisoformat(as_of[:10].replace("/", "-"))
    except ValueError:
        return None
    weekdays = "monday tuesday wednesday thursday friday saturday sunday".split()
    match = re.search(r"\b(yesterday|last (?:week|month|" + "|".join(weekdays) + r"))\b", query, re.I)
    if not match:
        return None
    phrase = match[1].lower()
    if phrase == "last week":
        end = anchor - timedelta(days=anchor.weekday()+1)
        return end - timedelta(days=6), end
    if phrase == "last month":
        end = anchor.replace(day=1) - timedelta(days=1)
        return end.replace(day=1), end
    delta = 1 if phrase == "yesterday" else (anchor.weekday() - weekdays.index(phrase[5:])) % 7 or 7
    target = anchor - timedelta(days=delta)
    return target, target


def _neighboring_quotes(store, long_cards, short_cards):
    """Anchor a small dialogue window to a short-term hit or a repeated top source."""
    first_refs = long_cards[0].item.turn_refs[-1:]
    repeated = [ref for ref in first_refs if any(ref in card.item.turn_refs for card in long_cards[1:3])]
    anchors = [card.item.turn_refs[0] for card in short_cards] or repeated
    if not anchors:
        return []
    turns = {turn.ref: turn for turn in store.get_all_turns()}
    snippets = []
    seen = set()
    for ref in anchors:
        anchor = turns.get(ref)
        if anchor is None:
            continue
        for offset in range(3):
            turn = turns.get(f"{anchor.session_id}:T{anchor.turn_id + offset}")
            if turn is None:
                break
            if turn.ref not in seen:
                quote = QuoteAnchor(turn.ref, turn.speaker, turn.role, turn.occurred_at, turn.text[:500])
                item = MemoryItem("segment_" + turn.ref, "episode", "Original dialogue",
                                  turn_refs=[turn.ref], quotes=[quote], created_at=turn.occurred_at)
                snippets.append(RetrievedMemory(item, 0))
                seen.add(turn.ref)
            if offset == 1 and ("?" not in turn.text or len(turn.text) > 300):
                break
    return snippets


def assemble_evidence(store, query, as_of, baseline, token_count, cap, *,
                      temporal=True, neighbors=True, top_k=24, stm_k=3, versioning=True, ranked=None,
                      query_vector=None):
    """Apply the verified date preference and source-neighbor policy before the token limit."""
    cards = list(baseline)
    interval = time_interval(query, as_of) if temporal else None
    if interval:
        heads = store._rank_candidates(query, top_k=len(store.get_all_memories()),
                                       enable_stm_fallback=False, enable_versioning=versioning,
                                       query_vector=query_vector)
        first_day, last_day = (day.isoformat() for day in interval)
        matching_rank = 0
        scored = []
        for card in heads:
            score = card.score
            event = (card.item.event_time or "")[:10]
            if first_day <= event <= last_day and re.fullmatch(r"\d{4}-\d\d-\d\d", event):
                matching_rank += 1
                score += 1 / (40 + matching_rank)
            scored.append((score, card))
        heads = [card for _, card in sorted(scored, key=lambda pair: -pair[0])[:top_k]]
        cards = heads + store._selective_stm_dereference(query, retrieved_ltm=heads, max_snippets=min(3, stm_k))

    if neighbors:
        short_cards = [card for card in cards if card.item.memory_id.startswith("stm_")]
        long_cards = [card for card in cards if not card.item.memory_id.startswith("stm_")]
        snippets = _neighboring_quotes(store, long_cards, short_cards) if long_cards else []
        if snippets:
            cards = long_cards[:1] + snippets + short_cards + long_cards[1:]

    cards = [replace(card, display_id=f"M{i}") for i, card in enumerate(cards, 1)]
    if ranked is not None:
        ranked.extend(cards)
    while cards and token_count(format_memories_for_reader(cards)) > cap:
        cards.pop()
    return cards


def compact_evidence(delivered, ranked, cap):
    """Keep delivered facts and anchors, then spend their released budget on ranked tail evidence."""
    kept = []
    seen = {}
    def duplicate(card):
        item = card.item
        if card.prior_versions or not item.turn_refs or item.memory_id.startswith(("stm_", "segment_")):
            return False
        matches = seen.setdefault(tuple(item.turn_refs), [])
        # Identical token sets cannot distinguish who did what, when or under which condition.
        return any(replace(item, memory_id=previous.memory_id) == previous for previous in matches)

    def record(card):
        if not card.prior_versions and not card.item.memory_id.startswith(("stm_", "segment_")):
            seen.setdefault(tuple(card.item.turn_refs), []).append(card.item)

    for card in delivered:
        if not duplicate(card):
            kept.append(replace(card, compact_quotes=True))
            record(card)
    if context_tokens(format_memories_for_reader(kept)) > cap:
        return delivered
    delivered_ids = {c.display_id for c in delivered}
    pending = [c for c in ranked if c.display_id not in delivered_ids]
    covered = {q.turn_ref for c in kept for q in c.item.quotes[:2] if q.quote}
    # Give never-shown sources the first opportunity, keeping the original rank within each pass.
    for want_new in (True, False):
        for card in pending:
            if card.display_id in delivered_ids or duplicate(card):
                continue
            refs = {q.turn_ref for q in card.item.quotes[:2] if q.quote}
            if bool(refs - covered) != want_new:
                continue
            proposal = sorted([*kept, replace(card, compact_quotes=True)], key=lambda c: int(c.display_id[1:]))
            if context_tokens(format_memories_for_reader(proposal)) <= cap:
                kept = proposal
                covered.update(refs)
                delivered_ids.add(card.display_id)
                record(card)
    return kept


def _semantic_order(cards, vector, embeddings):
    """Mix native rank and cosine midrank for allocating space, retaining ties."""
    scores = {}
    qnorm = np.linalg.norm(vector)
    for i, card in enumerate(cards):
        v = embeddings.get(card.item.memory_id)
        if v is not None:
            den = float(np.linalg.norm(v) * qnorm)
            if den > 0:
                scores[i] = float(np.dot(vector, v)) / den
    if not scores:
        return list(cards)
    percentiles = {}
    lower = 0
    for value, count in sorted(Counter(scores.values()).items()):
        percentiles[value] = (lower + count / 2) / len(scores)
        lower += count

    def weight(i):
        native = (len(cards) - i - 0.5) / len(cards)
        return (native + percentiles[scores[i]]) / 2 if i in scores else native

    return [cards[i] for i in sorted(range(len(cards)), key=weight, reverse=True)]


class LocalEmbedder:
    """Client for local Qwen3-Embedding-0.6B server (identical to SimpleMem & MemNexus)."""

    def __init__(self, url: str = EMBED_URL, timeout: float = 30.0) -> None:
        self.url = url
        self._client = httpx.Client(timeout=timeout)

    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        inputs = texts
        if is_query:
            inputs = [f"Instruct: Given a memory query, retrieve relevant memories\nQuery:{t}" for t in texts]
        resp = self._client.post(self.url, json={"input": inputs, "model": EMBED_MODEL})
        resp.raise_for_status()
        data = resp.json()["data"]
        vecs = np.asarray([row["embedding"] for row in data], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vecs / norms

    def close(self) -> None:
        self._client.close()


class DeftMemStore:
    """Two-table (turns + memories) store with deterministic episode/state separation."""

    def __init__(self, db_path: str | Path, embedder: LocalEmbedder | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()
        self._vec_cache: dict[str, np.ndarray] = {}

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS turns (
                turn_ref TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                turn_id INTEGER NOT NULL,
                dia_id TEXT NOT NULL,
                speaker TEXT NOT NULL,
                role TEXT NOT NULL,
                occurred_at TEXT NOT NULL,
                text TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memories (
                memory_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                status TEXT NOT NULL,
                version INTEGER NOT NULL,
                supersedes_id TEXT,
                state_key TEXT,
                session_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                embedding BLOB
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def add_turns(self, turns: list[Turn]) -> None:
        with self._lock:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO turns(turn_ref, session_id, turn_id, dia_id, speaker, role, occurred_at, text)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [(t.ref, t.session_id, t.turn_id, t.dia_id, t.speaker, t.role, t.occurred_at, t.text) for t in turns],
            )
            self.conn.commit()

    def get_turn(self, turn_ref: str) -> Turn | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT session_id, turn_id, dia_id, speaker, role, occurred_at, text FROM turns WHERE turn_ref = ?",
                (turn_ref,),
            ).fetchone()
        if not row:
            return None
        return Turn(*row)

    def get_all_turns(self) -> list[Turn]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT session_id, turn_id, dia_id, speaker, role, occurred_at, text FROM turns ORDER BY rowid ASC"
            ).fetchall()
        return [Turn(*r) for r in rows]

    def get_active_states(self, limit: int = 30) -> list[MemoryItem]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT payload_json FROM memories WHERE kind = 'state' AND status = 'active' ORDER BY rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [MemoryItem.from_dict(json.loads(r[0])) for r in rows if r and r[0] is not None]

    def get_all_memories(self) -> list[MemoryItem]:
        with self._lock:
            rows = self.conn.execute("SELECT payload_json FROM memories ORDER BY rowid ASC").fetchall()
        return [MemoryItem.from_dict(json.loads(r[0])) for r in rows if r and r[0] is not None]

    def get_memory(self, memory_id: str) -> MemoryItem | None:
        with self._lock:
            row = self.conn.execute("SELECT payload_json FROM memories WHERE memory_id = ?", (memory_id,)).fetchone()
        return MemoryItem.from_dict(json.loads(row[0])) if row and row[0] is not None else None

    def _find_exact_duplicate(self, kind: str, turn_refs: list[str], statement: str) -> MemoryItem | None:
        norm_stmt = re.sub(r"\s+", " ", statement.strip().lower())
        norm_refs = sorted(set(turn_refs))
        for item in self.get_all_memories():
            if item.kind != kind:
                continue
            if sorted(set(item.turn_refs)) == norm_refs:
                existing_norm = re.sub(r"\s+", " ", item.statement.strip().lower())
                if existing_norm == norm_stmt:
                    return item
        return None

    def _extract_best_quote(self, turn: Turn, raw_quote: str) -> str:
        text = turn.text.strip()
        q = (raw_quote or "").strip().strip('"').strip("'")
        if matches_source(q, text):
            return q
        # Case-insensitive exact substring recovery
        if q:
            idx = text.lower().find(q.lower())
            if idx != -1:
                return text[idx : idx + len(q)]
        # Fallback: pick the most overlapping sentence from turn.text (max 240 chars)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
        if not sentences:
            return text[:240]
        if q:
            q_toks = set(tokenize(q))
            best = max(sentences, key=lambda s: len(q_toks & set(tokenize(s))))
            return best[:280]
        return sentences[0][:280]

    def commit_candidate(
        self,
        *,
        kind: str,
        statement: str,
        keywords: list[str],
        entities: list[str],
        event_time: str | None,
        state_key: str | None,
        turn_refs: list[str],
        raw_quotes: list[dict[str, str]] | None,
        supersedes_id: str | None,
        session_id: str,
        created_at: str,
        defer_embedding: bool = False,
        recovered: bool = False,
    ) -> MemoryItem | None:
        """Atomically validate and store one memory candidate with provenance and state versioning."""
        stmt = re.sub(r"\s+", " ", (statement or "").strip())
        if not stmt:
            return None
        clean_kind = "state" if kind == "state" else "episode"

        # Resolve and verify turn_refs
        valid_turns: list[Turn] = []
        seen_refs: set[str] = set()
        for ref in turn_refs or []:
            r = str(ref).strip()
            if r in seen_refs:
                continue
            t = self.get_turn(r)
            if t is not None:
                valid_turns.append(t)
                seen_refs.add(r)
        if not valid_turns:
            return None

        verified_refs = [t.ref for t in valid_turns]
        dup = self._find_exact_duplicate(clean_kind, verified_refs, stmt)
        if recovered and dup is not None:
            return None  # Never replace metadata or display quotes of an accepted card.
        # Build verified QuoteAnchors
        quote_by_ref: dict[str, str] = {}
        for rq in raw_quotes or []:
            if isinstance(rq, dict) and rq.get("turn_ref"):
                quote_by_ref[str(rq["turn_ref"]).strip()] = str(rq.get("quote") or "")
        anchors: list[QuoteAnchor] = []
        for t in valid_turns:
            if recovered:
                q_text = quote_by_ref.get(t.ref)
                if not q_text or q_text not in t.text or t.session_id != session_id:
                    return None
            else:
                q_text = self._extract_best_quote(t, quote_by_ref.get(t.ref, stmt))
            anchors.append(
                QuoteAnchor(
                    turn_ref=t.ref,
                    speaker=t.speaker,
                    role=t.role,
                    occurred_at=t.occurred_at,
                    quote=q_text,
                )
            )

        if dup is not None:
            for anchor in anchors:
                if anchor not in dup.quotes:
                    dup.quotes.append(anchor)
            with self.conn:
                self.conn.execute("UPDATE memories SET payload_json=?, embedding=NULL WHERE memory_id=?",
                                  (json.dumps(dup.to_dict(), ensure_ascii=False), dup.memory_id))
            self._vec_cache.pop(dup.memory_id, None)
            return dup

        # Deterministic state-evolution gate:
        # 1) Only 'state' items can supersede an existing active 'state' item.
        # 2) Tentative/planned statements ("planning to move") must NEVER overwrite a current state!
        version = 1
        verified_supersedes: str | None = None
        if clean_kind == "state" and supersedes_id:
            target_id = str(supersedes_id).strip()
            old = self.get_memory(target_id)
            if (
                old is not None
                and old.session_id != session_id
                and old.state_key == str(state_key or "").strip().lower()
                and old.kind == "state"
                and old.status == "active"
                and not PLAN_MODALITY_RE.search(stmt)
            ):
                verified_supersedes = old.memory_id
                version = old.version + 1
        mem_id = f"m_{uuid.uuid4().hex[:10]}"
        item = MemoryItem(
            memory_id=mem_id,
            kind=clean_kind,
            statement=stmt,
            keywords=[str(k).strip() for k in (keywords or []) if str(k).strip()],
            entities=[str(e).strip() for e in (entities or []) if str(e).strip()],
            event_time=str(event_time).strip() if event_time else None,
            state_key=str(state_key).strip().lower() if state_key else None,
            turn_refs=verified_refs,
            quotes=anchors,
            status="active",
            version=version,
            supersedes_id=verified_supersedes,
            session_id=session_id,
            created_at=created_at,
        )

        emb_blob: bytes | None = None
        if self.embedder is not None and not defer_embedding:
            index_text = self._index_text(item)
            vec = self.embedder.embed([index_text], is_query=False)[0]
            emb_blob = vec.astype(np.float32).tobytes()
            self._vec_cache[mem_id] = vec

        self.conn.execute(
            """
            INSERT INTO memories(memory_id, kind, status, version, supersedes_id, state_key, session_id, created_at, payload_json, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item.memory_id,
                item.kind,
                item.status,
                item.version,
                item.supersedes_id,
                item.state_key,
                item.session_id,
                item.created_at,
                json.dumps(item.to_dict(), ensure_ascii=False),
                emb_blob,
            ),
        )
        self.conn.commit()
        return item

    @staticmethod
    def _index_text(item: MemoryItem) -> str:
        parts = [item.statement]
        if item.event_time:
            parts.append(f"Time: {item.event_time}")
        if item.entities:
            parts.append("Entities: " + ", ".join(item.entities))
        if item.keywords:
            parts.append("Keywords: " + ", ".join(item.keywords))
        if item.quotes:
            parts.append("Quotes: " + " | ".join(q.quote[:160] for q in item.quotes[:2]))
        return " ".join(parts)

    def ensure_embeddings(self) -> None:
        if self.embedder is None:
            return
        with self._lock:
            rows = self.conn.execute("SELECT memory_id, payload_json, embedding FROM memories").fetchall()
        missing_ids: list[str] = []
        missing_texts: list[str] = []
        for mid, pjson, blob in rows:
            if blob is not None:
                self._vec_cache[mid] = np.frombuffer(blob, dtype=np.float32)
            elif pjson is not None:
                item = MemoryItem.from_dict(json.loads(pjson))
                missing_ids.append(mid)
                missing_texts.append(self._index_text(item))
        if missing_ids:
            for start in range(0, len(missing_ids), 32):
                b_ids = missing_ids[start : start + 32]
                b_txt = missing_texts[start : start + 32]
                vecs = self.embedder.embed(b_txt, is_query=False)
                with self._lock:
                    for mid, vec in zip(b_ids, vecs):
                        self._vec_cache[mid] = vec
                        self.conn.execute(
                            "UPDATE memories SET embedding = ? WHERE memory_id = ?",
                            (vec.astype(np.float32).tobytes(), mid),
                        )
                    self.conn.commit()

    def _rank_turns(self, query: str, *, exclude_refs: set[str], limit: int) -> list[tuple[float, Turn]]:
        """BM25 over full turns in stable insertion order, before any excerpting."""
        turns = self.get_all_turns()
        if not turns:
            return []
        q_toks = tokenize(query)
        if not q_toks:
            return []
        doc_toks = {t.ref: tokenize(t.text) for t in turns}
        df: Counter[str] = Counter()
        for toks in doc_toks.values():
            for tok in set(toks):
                df[tok] += 1
        n_docs = len(turns)
        avgdl = sum(len(toks) for toks in doc_toks.values()) / max(n_docs, 1)
        scored: list[tuple[float, Turn]] = []
        for t in turns:
            if t.ref in exclude_refs:
                continue
            toks = doc_toks[t.ref]
            if not toks:
                continue
            tf = Counter(toks)
            dl = len(toks)
            sc = 0.0
            for qt in q_toks:
                if qt not in tf:
                    continue
                idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                sc += idf * ((tf[qt] * 2.5) / (tf[qt] + 1.5 * (0.25 + 0.75 * dl / max(avgdl, 1.0))))
            if sc > 0:
                scored.append((sc, t))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:limit]

    def _bm25_turn_snippets(
        self,
        query: str,
        *,
        exclude_refs: set[str],
        limit: int = 4,
    ) -> list[RetrievedMemory]:
        """Deterministic zero-LLM STM fallback: surface top raw turn snippets for fine-grained unpromoted details."""
        out: list[RetrievedMemory] = []
        q_set = set(tokenize(query))
        for sc, t in self._rank_turns(query, exclude_refs=exclude_refs, limit=limit):
            # Extract most relevant 360-char snippet from raw turn text
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t.text.strip()) if s.strip()]
            if sents:
                best_idx = max(range(len(sents)), key=lambda i: len(q_set & set(tokenize(sents[i]))))
                lo = max(0, best_idx - 1)
                hi = min(len(sents), best_idx + 2)
                snippet = " ".join(sents[lo:hi])[:380]
            else:
                snippet = t.text.strip()[:380]
            pseudo = MemoryItem(
                memory_id=f"stm_{t.ref}",
                kind="episode",
                statement=f"[Raw Session {t.session_id} Turn ({t.speaker})]: {snippet}",
                turn_refs=[t.ref],
                quotes=[
                    QuoteAnchor(
                        turn_ref=t.ref,
                        speaker=t.speaker,
                        role=t.role,
                        occurred_at=t.occurred_at,
                        quote=snippet[:260],
                    )
                ],
                status="active",
                version=1,
                session_id=t.session_id,
                created_at=t.occurred_at,
            )
            out.append(RetrievedMemory(item=pseudo, score=sc))
        return out

    def _supplement(self, query, cards, vector, *, context_cap=None):
        """Q appends at most one literal source unit. No old evidence or stored state changes."""
        from .handoff_spans import structurally_bounded_units

        if not cards or self.embedder is None or vector is None:
            return cards
        old_size = context_tokens(format_memories_for_reader(cards))
        limit = old_size + SUPPLEMENT_TOKENS
        if context_cap is not None:
            limit = min(limit, context_cap)
        if limit <= old_size:
            return cards

        shown = {}
        for card in cards:
            for i, item in enumerate([card.item, *card.prior_versions]):
                for anchor in item.quotes[:1 if i else 2]:
                    shown.setdefault(anchor.turn_ref, []).append(" ".join(anchor.quote.split()))

        display = "M" + str(max(int(c.display_id[1:]) for c in cards) + 1)
        choices = []
        for _, turn in self._rank_turns(query, exclude_refs=set(), limit=6):
            for lo, hi, _, _ in structurally_bounded_units(turn.text, supplement=True):
                text = turn.text[lo:hi]
                folded = " ".join(text.split())
                if not folded or any(folded in q for q in shown.get(turn.ref, ())):
                    continue
                anchor = QuoteAnchor(turn.ref, turn.speaker, turn.role, turn.occurred_at, text)
                item = MemoryItem(f"supplement_{turn.ref}_{lo}_{hi}", "episode", "Original dialogue",
                                  turn_refs=[turn.ref], quotes=[anchor], session_id=turn.session_id,
                                  created_at=turn.occurred_at)
                extra = RetrievedMemory(item, 0., display, source_span=(lo, hi))
                # Apply the trial's standalone size check before embedding potentially long list items.
                if context_tokens(format_memories_for_reader([extra])) <= SUPPLEMENT_TOKENS + 5:
                    choices.append((text, extra))

        # Score identical text once, retaining all source identities for stable tie breaking.
        unique = list(dict.fromkeys(text for text, _ in choices))
        scores = {}
        for start in range(0, len(unique), 32):
            batch = unique[start:start + 32]
            vectors = self.embedder.embed(batch, is_query=False)
            for text, emb in zip(batch, vectors, strict=True):
                score = float(np.dot(vector, emb))
                if not math.isfinite(score):
                    raise ValueError("Non-finite short-term similarity")
                scores[text] = score

        for _, extra in sorted(choices, key=lambda choice: -scores[choice[0]]):
            candidate = [*cards, extra]
            if context_tokens(format_memories_for_reader(candidate)) <= limit:
                return candidate
        return cards

    def retrieve(
        self, query: str, *, top_k: int = 24, enable_versioning: bool = True,
        enable_ltm: bool = True, enable_stm_fallback: bool = True, stm_k: int = 3,
        as_of: str | None = None, context_cap: int | None = None,
        enable_quotes: bool = True, use_local_context: bool = True,
        semantic_attention: bool = True, supplement: bool = True,
    ) -> list[RetrievedMemory]:
        """Return exactly the numbered evidence used by the reader under this budget."""
        full = use_local_context and enable_ltm and enable_quotes and enable_stm_fallback and stm_k > 0
        vector = None
        if full and semantic_attention and self.embedder is not None:
            vector = self.embedder.embed([query], is_query=True)[0]
        cards = self._rank_candidates(query, top_k=top_k, enable_versioning=enable_versioning,
                                      enable_ltm=enable_ltm, enable_stm_fallback=enable_stm_fallback,
                                      stm_k=stm_k, query_vector=vector)
        if not cards:
            return cards
        if full:
            from .handoff_spans import _OPTIONS, localize_quotes

            cap = context_cap if context_cap is not None else context_tokens(format_memories_for_reader(cards))
            ranked = []
            cards = assemble_evidence(self, query, as_of, cards, context_tokens, cap,
                                      top_k=top_k, stm_k=stm_k, versioning=enable_versioning, ranked=ranked,
                                      query_vector=vector)
            # With no caller-supplied cap, Scale-Full freezes the post-assembly displayed size.
            delivered = localize_quotes(self, query, cards, context_cap=context_cap)
            options = _OPTIONS.search(query)
            if not options:
                budget = context_cap if context_cap is not None else context_tokens(format_memories_for_reader(cards))
                delivered = compact_evidence(delivered, ranked, budget)
            if vector is None or not delivered:
                return delivered
            # S uses precisely the visible native packet as its spending ceiling.
            limit = context_tokens(format_memories_for_reader(delivered))
            if context_cap is not None:
                limit = min(limit, context_cap)
            order = _semantic_order(ranked, vector, self._vec_cache)
            prefix = list(order)
            while prefix and context_tokens(format_memories_for_reader(prefix)) > limit:
                prefix.pop()
            if prefix:
                chosen = localize_quotes(self, query, prefix, context_cap=limit)
                # Preserve source order before computing backward quote pointers.
                chosen = sorted(chosen, key=lambda c: int(c.display_id[1:]))
                if not options:
                    chosen = compact_evidence(chosen, order, limit)
                if chosen and context_tokens(format_memories_for_reader(chosen)) <= limit:
                    delivered = chosen
            if supplement:
                return self._supplement(query, delivered, vector, context_cap=context_cap)
            return delivered
        if context_cap is not None:
            while cards and context_tokens(format_memories_for_reader(cards, enable_quotes=enable_quotes)) > context_cap:
                cards.pop()
        return cards

    def _rank_candidates(
        self,
        query: str,
        *,
        top_k: int = 20,
        enable_versioning: bool = True,
        enable_ltm: bool = True,
        enable_stm_fallback: bool = True,
        stm_k: int = 4,
        query_vector: np.ndarray | None = None,
    ) -> list[RetrievedMemory]:
        """Single-pass hybrid retrieval combining LTM disambiguated/versioned facts + STM raw turn fallback."""
        if not enable_ltm:
            stm_only = self._bm25_turn_snippets(query, exclude_refs=set(), limit=top_k)
            for idx, rm in enumerate(stm_only, 1):
                rm.display_id = f"M{idx}"
            return stm_only

        all_items = self.get_all_memories()
        if not all_items:
            stm_only = self._bm25_turn_snippets(query, exclude_refs=set(), limit=top_k) if enable_stm_fallback else []
            for idx, rm in enumerate(stm_only, 1):
                rm.display_id = f"M{idx}"
            return stm_only

        by_id = {m.memory_id: m for m in all_items}
        # Map old_id -> newer MemoryItem so hitting an older version deterministically resolves to active head
        newer_of: dict[str, MemoryItem] = {}
        if enable_versioning:
            for m in all_items:
                if m.supersedes_id in by_id and by_id[m.supersedes_id].status == "superseded":
                    newer_of[m.supersedes_id] = m

        def resolve_head(m: MemoryItem) -> MemoryItem:
            cur = m
            seen = {cur.memory_id}
            while cur.memory_id in newer_of and newer_of[cur.memory_id].memory_id not in seen:
                cur = newer_of[cur.memory_id]
                seen.add(cur.memory_id)
            return cur

        # Keep ALL memories searchable so lexical cues in v1 are never lost!
        pool = list(all_items)

        # 1. Dense semantic ranking
        dense_ranks: dict[str, int] = {}
        if self.embedder is not None:
            self.ensure_embeddings()
            q_vec = query_vector if query_vector is not None else self.embedder.embed([query], is_query=True)[0]
            scored_dense: list[tuple[float, str]] = []
            for m in pool:
                v = self._vec_cache.get(m.memory_id)
                sim = float(np.dot(q_vec, v)) if v is not None else 0.0
                scored_dense.append((sim, m.memory_id))
            scored_dense.sort(key=lambda x: x[0], reverse=True)
            for rank, (_, mid) in enumerate(scored_dense, 1):
                dense_ranks[mid] = rank

        # 2. BM25 lexical ranking over statement + keywords + entities + quotes
        q_toks = tokenize(query)
        doc_toks = {m.memory_id: tokenize(self._index_text(m)) for m in pool}
        df: Counter[str] = Counter()
        for toks in doc_toks.values():
            for t in set(toks):
                df[t] += 1
        n_docs = len(pool)
        avgdl = sum(len(t) for t in doc_toks.values()) / max(n_docs, 1)
        bm25_scores: list[tuple[float, str]] = []
        for m in pool:
            toks = doc_toks[m.memory_id]
            tf = Counter(toks)
            dl = len(toks)
            s = 0.0
            for qt in q_toks:
                if qt not in tf:
                    continue
                idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                num = tf[qt] * 2.5
                den = tf[qt] + 1.5 * (0.25 + 0.75 * dl / max(avgdl, 1.0))
                s += idf * (num / den)
            bm25_scores.append((s, m.memory_id))
        bm25_scores.sort(key=lambda x: x[0], reverse=True)
        lex_ranks = {mid: rank for rank, (sc, mid) in enumerate(bm25_scores, 1) if sc > 0}

        # 3. Entity / keyword exact boost
        q_lower = query.lower()
        entity_bonus: dict[str, float] = {}
        for m in pool:
            hits = sum(1 for e in (m.entities + m.keywords) if len(e) >= 3 and e.lower() in q_lower)
            if hits:
                entity_bonus[m.memory_id] = min(0.02 * hits, 0.08)

        # Reciprocal Rank Fusion (RRF)
        rrf: list[tuple[float, MemoryItem]] = []
        for m in pool:
            sc = 0.0
            if m.memory_id in dense_ranks:
                sc += 1.0 / (40.0 + dense_ranks[m.memory_id])
            if m.memory_id in lex_ranks:
                sc += 0.85 / (40.0 + lex_ranks[m.memory_id])
            sc += entity_bonus.get(m.memory_id, 0.0)
            rrf.append((sc, m))
        rrf.sort(key=lambda x: x[0], reverse=True)

        selected: list[RetrievedMemory] = []
        included_ids: set[str] = set()
        covered_turn_refs: set[str] = set()
        for sc, raw_m in rrf:
            if len(selected) >= top_k:
                break
            m = resolve_head(raw_m) if enable_versioning else raw_m
            if m.memory_id in included_ids:
                continue
            priors: list[MemoryItem] = []
            if enable_versioning and m.supersedes_id:
                cur = by_id.get(m.supersedes_id)
                while cur is not None and len(priors) < 3:
                    priors.append(cur)
                    if cur.status == "superseded":
                        included_ids.add(cur.memory_id)
                    covered_turn_refs.update(cur.turn_refs)
                    cur = by_id.get(cur.supersedes_id) if cur.supersedes_id else None
                priors.reverse()
            included_ids.add(m.memory_id)
            covered_turn_refs.update(m.turn_refs)
            selected.append(RetrievedMemory(item=m, score=sc, prior_versions=priors))

        if enable_stm_fallback and stm_k > 0:
            stm_hits = self._selective_stm_dereference(query, retrieved_ltm=selected, max_snippets=min(stm_k, 3))
            selected.extend(stm_hits)

        # Assign stable 1-based display IDs M1..Mk
        for idx, rm in enumerate(selected, 1):
            rm.display_id = f"M{idx}"
        return selected

    def _selective_stm_dereference(
        self,
        query: str,
        *,
        retrieved_ltm: list[RetrievedMemory],
        max_snippets: int = 3,
    ) -> list[RetrievedMemory]:
        """Selective high-IDF STM dereferencing:
        Keep all top_k LTM facts intact, and append 1-3 raw turn snippets ONLY when a specific
        low-frequency query token (1 <= df <= 4 across turns) is absent from retrieved LTM surface text.
        """
        turns = self.get_all_turns()
        if not turns:
            return []
        q_toks = tokenize(query)
        if not q_toks:
            return []

        ltm_tokens: set[str] = set()
        for rm in retrieved_ltm:
            ltm_tokens.update(tokenize(rm.item.statement))
            for q in rm.item.quotes:
                ltm_tokens.update(tokenize(q.quote))

        doc_toks = {t.ref: set(tokenize(t.text)) for t in turns}
        df: Counter[str] = Counter()
        for tset in doc_toks.values():
            for tok in tset:
                df[tok] += 1

        missing_rare = [qt for qt in set(q_toks) if 1 <= df[qt] <= 4 and qt not in ltm_tokens]
        if not missing_rare:
            return []

        referenced_turns = {ref for rm in retrieved_ltm for ref in rm.item.turn_refs}
        scored: list[tuple[float, Turn]] = []
        q_set = set(q_toks)
        for t in turns:
            tset = doc_toks[t.ref]
            rare_hits = sum(1 for rt in missing_rare if rt in tset)
            if rare_hits == 0:
                continue
            overlap = len(q_set & tset)
            ptr_bonus = 0.5 if t.ref in referenced_turns else 0.0
            scored.append((rare_hits * 3.0 + overlap * 0.5 + ptr_bonus, t))
        scored.sort(key=lambda x: x[0], reverse=True)

        out: list[RetrievedMemory] = []
        rare_set = set(missing_rare)
        for sc, t in scored[:max_snippets]:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t.text.strip()) if s.strip()]
            if sents:
                best_idx = max(
                    range(len(sents)),
                    key=lambda i: (len(rare_set & set(tokenize(sents[i]))) * 4 + len(q_set & set(tokenize(sents[i])))),
                )
                lo = max(0, best_idx - 1)
                hi = min(len(sents), best_idx + 2)
                snippet = " ".join(sents[lo:hi])[:400]
            else:
                snippet = t.text.strip()[:400]
            pseudo = MemoryItem(
                memory_id=f"stm_{t.ref}",
                kind="episode",
                statement=f"[Verbatim Turn Detail ({t.speaker}, {t.occurred_at})]: {snippet}",
                turn_refs=[t.ref],
                quotes=[
                    QuoteAnchor(
                        turn_ref=t.ref,
                        speaker=t.speaker,
                        role=t.role,
                        occurred_at=t.occurred_at,
                        quote=snippet[:280],
                    )
                ],
                status="active",
                version=1,
                session_id=t.session_id,
                created_at=t.occurred_at,
            )
            out.append(RetrievedMemory(item=pseudo, score=sc))
        return out
