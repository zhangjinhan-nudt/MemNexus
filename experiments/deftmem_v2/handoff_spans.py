"""Select source-backed quotes within the retrieval budget, preserving card order."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache

from .models import format_memories_for_reader
from .store import context_tokens, matches_source, tokenize

BULLET = re.compile(r"^(?:\d+[.)]|[-*+•])\s+")
MARKDOWN_HEADER = re.compile(r"^(?:#{1,6}\s|\*\*[^*]+\*\*:?$)")
GENERIC = set(
    "remind earlier previous going back told remember many much average number percent percentage rate kind kinds types type step steps things list goals objectives have get using use used chat conversation mentioned wanted proposed outlined any than could were about happened project some main previously".split()
)
NUMERIC = re.compile(
    r"\b(?:how (?:many|much)|number of|percentage?|average|rate|improvement|proportion|ratio|quantity)\b",
    re.I,
)
LIST = re.compile(
    r"\b(?:list|which|types?|kinds?|processes|steps?|ways|objectives?|goals?|recommendations?|examples?|what (?:are|were)|methods?|stages?)\b",
    re.I,
)
THEME = re.compile(
    r"\b(?:themes?|purpose|topics?|subject)\b|\bwhat (?:is|was) [^.?!]{1,65} about\b",
    re.I,
)
NUMVAL = re.compile(r"(?<!\w)\d+(?:\.\d+)?(?:\s*%|\b)")
ATTRIBUTE = re.compile(r"\(\s*\d+(?:\.\d+)?\s*\)")


@lru_cache(maxsize=65536)
def terms(text):
    def norm(t):
        if len(t) > 4 and t.endswith("ies"):
            return t[:-3] + "y"
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            return t[:-1]
        return t

    return frozenset(
        norm(t) for t in tokenize(text) if t not in GENERIC and not t.isdecimal()
    )


@dataclass(frozen=True)
class Unit:
    start: int
    end: int
    kind: str
    heading: str = ""


@lru_cache(maxsize=4096)
def units(text):
    """Emit source spans; no section candidate can pass a subsequent heading."""
    lines = list(re.finditer(r"(?m)^[^\r\n]*\S[^\r\n]*$", text))
    result = []
    heading = None
    children = []

    def finish():
        if heading is not None and children:
            # The range is contiguous, and contains whole list items including wrapped continuations.
            result.append(
                Unit(heading.start(), children[-1].end(), "list", heading[0].strip())
            )

    for line in lines:
        value = line[0].strip()
        bullet = BULLET.match(value)
        body = value[bullet.end() :].strip() if bullet else value
        header = (body.endswith(":") and len(body) < 125) or MARKDOWN_HEADER.match(body)
        if header:
            finish()
            heading = line
            children = []
            if ATTRIBUTE.search(body):
                result.append(Unit(line.start(), line.end(), "attribute", body))
            continue
        if bullet:
            children.append(line)
            result.append(
                Unit(
                    line.start(),
                    line.end(),
                    "item",
                    heading[0].strip() if heading else "",
                )
            )
        else:
            # A paragraph separates list blocks. Indented continuation lines belong to their item.
            if children and line[0][0].isspace():
                children.append(line)
                continue
            if children:
                finish()
                heading = None
                children = []
            for sentence in re.finditer(
                r"(?:[^.!?]|[.!?](?!\s))+(?:[.!?](?=\s|$)|$)", line[0]
            ):
                start = sentence.start()
                while start < sentence.end() and line[0][start].isspace():
                    start += 1
                if start < sentence.end():
                    result.append(
                        Unit(
                            line.start() + start,
                            line.start() + sentence.end(),
                            "sentence",
                        )
                    )
    finish()
    return tuple(result)


def select_span(text, old, question, card_terms):
    if len(text) <= 500 and not (
        len(old) >= 100 and len(text) > len(old) and old[-1:].isalnum()
    ):
        return None
    q = terms(question)
    numeric = bool(NUMERIC.search(question))
    listing = bool(LIST.search(question))
    thematic = bool(THEME.search(question))
    if not q or not (numeric or listing or thematic):
        return None
    old_terms = terms(old)
    old_numeric = bool(NUMVAL.search(old))
    cap = context_tokens(old)
    candidates = []
    blocks = units(text)
    # When the question names a section, candidates must belong to this object.
    # Generic words shared by several headings cannot select a unique source section.
    sections = {u.heading for u in blocks if u.kind == "list" and u.heading}
    named = sorted(((len(terms(head) & q), head) for head in sections), reverse=True)
    target = (
        named[0][1]
        if (len(named) >= 2 and named[0][0] >= 2 and named[0][0] > named[1][0])
        else None
    )
    for unit in blocks:
        if target and unit.heading != target:
            continue
        value = text[unit.start : unit.end].strip()
        if not value or value in old or len(value) > max(60, len(old) * 2):
            continue
        hit = q & terms(value)
        header_hit = q & terms(unit.heading)
        label_words = set(tokenize(unit.heading)) & set(tokenize(question))
        label_words -= {
            "the",
            "are",
            "were",
            "this",
            "our",
            "my",
            "me",
            "we",
            "a",
            "an",
            "i",
        }
        new = hit - old_terms
        specific = 0
        if numeric and unit.kind == "attribute" and hit:
            specific = 5
        elif (
            numeric
            and unit.kind in ("sentence", "item")
            and NUMVAL.search(BULLET.sub("", value))
            and len(hit) >= 3
        ):
            if old_numeric and not new:
                continue
            specific = 3
        elif (
            listing
            and unit.kind == "list"
            and label_words
            and (header_hit or q & terms(text[:500]))
        ):
            specific = 4
        elif thematic and unit.kind == "sentence" and len(hit) >= 2 and new:
            specific = 1
        if not specific:
            continue
        cost = context_tokens(value)
        if cost > cap:
            continue
        # Prefer an exact heading/attribute over incidental mentions in long body text.
        score = (
            specific,
            len(header_hit),
            len(hit),
            len(new),
            len(terms(value) & card_terms),
            -unit.start,
        )
        candidates.append((score, unit, value))
    return max(candidates, key=lambda a: a[0]) if candidates else None


def frozen_localize(store, query, cards):
    """Keep the selected cards, order, and references; replace at most one quote.

    The budget is the evidence actually delivered before localization. Inputs
    and database records remain untouched, including historical versions.
    """
    if not cards or not (
        NUMERIC.search(query) or LIST.search(query) or THEME.search(query)
    ):
        return cards
    wanted = {ref for card in cards if card.item.quotes for ref in card.item.turn_refs}
    turns = {ref: t for ref in wanted if (t := store.get_turn(ref)) is not None}
    if not any(len(turn.text) > 500 for turn in turns.values()):
        return cards
    options = []
    for i, card in enumerate(cards):
        item = card.item
        synthetic = item.memory_id.startswith(("segment_", "stm_"))
        selective = item.memory_id.startswith("stm_")
        cues = (
            frozenset()
            if synthetic
            else terms(" ".join([item.statement, *item.entities, *item.keywords]))
        )
        for j, quote in enumerate(item.quotes[:2]):
            same = []
            for ref in item.turn_refs:
                turn = turns.get(ref)
                if turn is None or (quote.occurred_at, quote.speaker, quote.role) != (
                    turn.occurred_at,
                    turn.speaker,
                    turn.role,
                ):
                    continue
                if matches_source(quote.quote, turn.text, folded=selective):
                    same.append(turn)
            if (
                len(same) != 1
                or same[0].ref != quote.turn_ref
                or len(same[0].text) <= 500
            ):
                continue
            choice = select_span(same[0].text, quote.quote, query, cues)
            if choice:
                priority, _, value = choice
                statement = item.statement
                if selective:
                    prefix, marker, original = statement.partition(")]: ")
                    if not marker or not original.startswith(quote.quote):
                        continue
                    statement = prefix + marker + value
                options.append((priority, i, j, value, statement))
    if not options:
        return cards
    cap = context_tokens(format_memories_for_reader(cards))
    for _, i, j, value, statement in sorted(options, key=lambda x: x[0], reverse=True):
        proposal = list(cards)
        item = cards[i].item
        quotes = list(item.quotes)
        quotes[j] = replace(quotes[j], quote=value)
        proposal[i] = replace(
            cards[i], item=replace(item, statement=statement, quotes=quotes)
        )
        if context_tokens(format_memories_for_reader(proposal)) <= cap:
            return proposal
    return cards


@dataclass(frozen=True)
class Extract:
    ranges: tuple

    def render(self, raw):
        return " […] ".join(raw[left:right] for left, right in self.ranges)


def label_extracts(text, query):
    """Read absolute ranges from exactly one unambiguously named source section."""
    q = terms(query)
    lists = [u for u in units(text) if u.kind == "list" and u.heading]
    if LIST.search(query) and lists:
        ranked = sorted(lists, key=lambda u: len(q & terms(u.heading)), reverse=True)
        section = ranked[0]
        score = len(q & terms(section.heading))
        runner_up = len(q & terms(ranked[1].heading)) if len(ranked) > 1 else 0
        if score >= 2 and score > runner_up:
            # A fully labeled flat glossary can be shown as disjoint literal excerpts.
            # Refuse nested lists, unlabeled/qualifying clauses and ambiguous label boundaries.
            lines = list(
                re.finditer(
                    r"(?m)^[^\r\n]*\S[^\r\n]*$", text[section.start : section.end]
                )
            )
            header = re.match(
                r"^\s*(?:\d+[.)]\s*|[-*+•]\s*)?(?P<label>[^:\n]{1,100}:)\s*$",
                lines[0][0],
            )
            if not header or len(lines) < 3:
                return
            spans = [
                (
                    section.start + header.start("label"),
                    section.start + header.end("label"),
                )
            ]
            for line in lines[1:]:
                match = re.fullmatch(
                    r"(?:[-*+•]|\d+[.)])\s+(?P<label>[A-Za-z][\w ,/&()'-]{1,75}):\s+\S.*",
                    line[0],
                )
                if (
                    not match
                    or len(match["label"].split()) > 10
                    or re.search(
                        r"\b(?:except|unless|only if|no longer|not used|may not|cannot|optional|proposed|planned)\b",
                        line[0][match.end("label") :],
                        re.I,
                    )
                ):
                    return
                spans.append(
                    (
                        section.start + line.start() + match.start("label"),
                        section.start + line.start() + match.end("label"),
                    )
                )
            # Compact quotes never create numeric operands for deterministic execution.
            if any(re.search(r"\d|\bweek\b", text[a:b], re.I) for a, b in spans):
                return
            yield score, Extract(tuple(spans))


def propose_labels(store, query, parent, cap):
    """One literal quote slot; preserve every other displayed card, its order and metadata."""
    choices = []
    for i, card in enumerate(parent):
        item = card.item
        if item.memory_id.startswith(("segment_", "stm_")):
            continue
        for j, quote in enumerate(item.quotes[:2]):
            if not quote.quote:
                continue
            matches = []
            for ref in item.turn_refs:
                turn = store.get_turn(ref)
                if (
                    turn
                    and (quote.speaker, quote.role, quote.occurred_at)
                    == (turn.speaker, turn.role, turn.occurred_at)
                    and matches_source(quote.quote, turn.text)
                ):
                    matches.append(turn)
            if len(matches) != 1 or matches[0].ref != quote.turn_ref:
                continue
            turn = matches[0]
            if len(turn.text) <= 500:
                continue
            for strength, extract in label_extracts(turn.text, query):
                new = extract.render(turn.text)
                if new in quote.quote or context_tokens(new) > 240:
                    continue
                choices.append((strength, i, j, new))
    for _, i, j, new in sorted(choices, key=lambda c: -c[0]):
        item = parent[i].item
        quotes = list(item.quotes)
        quotes[j] = replace(quotes[j], quote=new)
        changed = list(parent)
        changed[i] = replace(parent[i], item=replace(item, quotes=quotes))
        cost = context_tokens(format_memories_for_reader(changed))
        if cost <= cap:
            return changed
    return parent


def retained_quotes(store, query, cards, *, context_cap=None):
    localized = frozen_localize(store, query, cards)
    if localized is not cards or not LIST.search(query):
        return localized
    cap = (
        context_tokens(format_memories_for_reader(cards))
        if context_cap is None
        else context_cap
    )
    return propose_labels(store, query, cards, cap)


FRONT_CARDS = 6
_OPTIONS = re.compile(r"(?:^|\n)\s*Choose exactly one option\b", re.I)
_LINE = re.compile(r"(?m)^[^\r\n]*\S[^\r\n]*$")
_PART = re.compile(r"[^\r\n]*\S[^\r\n]*")
_NUMBERED = re.compile(r"(?<!\S)(\d{1,3})([.)])(?=[ \t]+\S)")
_SENTENCE = re.compile(r"\S(?:[^.!?]|[.!?](?!\s|$))*[.!?]?(?=\s|$)")


@lru_cache(maxsize=32768)
def local_terms(text):
    """Light stemming for ranking snippets inside one turn only."""
    words = set()
    for word in tokenize(text):
        if word in GENERIC or word in {
            "going",
            "wondering",
            "follow",
            "conversation",
            "discussed",
            "said",
            "mentioned",
            "tell",
            "please",
        }:
            continue
        if len(word) > 5 and word.endswith("ing"):
            stem = word[:-3]
        elif len(word) > 4 and word.endswith("ied"):
            stem = word[:-3] + "y"
        elif len(word) > 4 and word.endswith("ed"):
            stem = word[:-2]
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            stem = word[:-1]
        else:
            stem = word
        if len(stem) > 2:
            words.add(stem)
    return frozenset(words)


_QUOTE_LINE = re.compile(r"(?m)^(?=[ \t]*\S)[^\r\n]+(?=\r?$)")
_STOP = re.compile(r"""[.!?]+["')\]’”]*(?=\s|$)""")
_INITIAL_OR_TITLE = re.compile(r"(?<![\w.])[A-Z][b-df-hj-np-tv-xz]{0,2}\.$")


def _sentences(line):
    """Yield literal offsets. Keep initials and short contracted titles with names."""
    line = line.rstrip()
    start = len(line) - len(line.lstrip())
    for stop in _STOP.finditer(line):
        end = stop.end()
        nxt = end
        while nxt < len(line) and line[nxt].isspace():
            nxt += 1
        if (nxt + 1 < len(line) and line[nxt].isupper() and not line[nxt + 1].isspace()
                and stop[0] == "."
                and _INITIAL_OR_TITLE.search(line, 0, end)):
            continue
        if start < end:
            yield start, end
        start = nxt
    if start < len(line):
        yield start, len(line)


@lru_cache(maxsize=8192)
def structurally_bounded_units(text, *, supplement=False):
    """Return a scoring span and a display span, bounded by list items and narrative lines."""
    lines = []
    # Keep B spans unchanged. Q needs standalone sentences, not their display neighbors.
    for physical in (_QUOTE_LINE if supplement else _LINE).finditer(text):
        markers = list(_NUMBERED.finditer(text, physical.start(), physical.end()))
        if len(markers) < 2:
            lines.append(physical)
            continue
        if supplement and all(m[2] == "." for m in markers):
            intro = text[physical.start():markers[0].start()].rstrip()
            if intro and not intro.endswith((":", ".", "!", "?")):
                lines.append(physical)
                continue
        nums = [int(m[1]) for m in markers]
        if len({m[2] for m in markers}) != 1 or any(
            b != a + 1 for a, b in zip(nums, nums[1:])
        ):
            # Ambiguous inline notation cannot be delivered as one coherent source item.
            continue
        starts = sorted({physical.start(), *(m.start() for m in markers)})
        for a, b in zip(starts, starts[1:] + [physical.end()]):
            end = a + len(text[a:b].rstrip())
            if a < end:
                lines.append(_PART.fullmatch(text, a, end))
    result = []
    i = 0
    while i < len(lines):
        line = lines[i]
        value = line[0].strip()
        if (
            value.endswith(":")
            or MARKDOWN_HEADER.match(value)
            or value.isupper()
            and len(value) < 80
        ):
            i += 1
            continue
        if BULLET.match(value):
            end = line.end()
            j = i + 1
            while j < len(lines):
                nxt = lines[j]
                if (
                    (supplement and text[end:nxt.start()] not in ("\n", "\r\n"))
                    or not nxt[0][0].isspace()
                    or BULLET.match(nxt[0].strip())
                    or nxt[0].rstrip().endswith(":")
                    or MARKDOWN_HEADER.match(nxt[0].strip())
                ):
                    break
                end = nxt.end()
                j += 1
            result.append((line.start(), end, line.start(), end))
            i = j
            continue
        # A physical line is an upper boundary in formatted scripts and source documents.
        if supplement:
            for a, b in _sentences(line[0]):
                if b - a <= 380:
                    start, end = line.start() + a, line.start() + b
                    result.append((start, end, start, end))
            i += 1
            continue
        sentences = list(_SENTENCE.finditer(line[0]))
        for n, sentence in enumerate(sentences):
            start = line.start() + sentence.start()
            end = line.start() + sentence.end()
            if end - start > 380:
                continue
            left = start
            right = end
            if n and end - (line.start() + sentences[n - 1].start()) <= 380:
                left = line.start() + sentences[n - 1].start()
            if (
                n + 1 < len(sentences)
                and line.start() + sentences[n + 1].end() - left <= 380
            ):
                right = line.start() + sentences[n + 1].end()
            result.append((start, end, left, right))
        i += 1
    return tuple(result)


def choose_long(text, question_terms, statement, quote):
    known = local_terms(statement + " " + quote)
    missing = question_terms - known
    previous = local_terms(quote) & question_terms
    choices = []
    sections = [u for u in units(text) if u.kind == "list" and u.heading]
    named = sorted(
        (
            (len(local_terms(s.heading) & question_terms), s.start, s.end)
            for s in sections
        ),
        reverse=True,
    )
    scope = None
    if len(named) >= 2 and named[0][0] >= 2:
        if named[0][0] == named[1][0]:
            return None
        scope = named[0][1:]
    for start, end, left, right in structurally_bounded_units(text):
        if scope and not (scope[0] <= left and right <= scope[1]):
            continue
        cues = local_terms(text[start:end]) & question_terms
        if not cues or not (cues & missing or len(cues) >= 2 and cues - previous):
            continue
        piece = text[left:right]
        if piece in quote:
            continue
        # Prefer the unit carrying the missing attribute; neighbours only supply referents.
        score = (
            len(cues & missing),
            len(cues),
            len(local_terms(piece) & question_terms),
            -start,
        )
        choices.append((score, left, right))
    winner = max(choices, default=None)
    if winner and winner[2] - winner[1] > 380:
        return None
    return winner[1:] if winner else None


def expand_front_quotes(store, query, original, parent, cap):
    """Expand verified sources of the first six cards, dropping at most two trailing cards."""
    if not parent or _OPTIONS.search(query):
        return parent
    qterms = local_terms(query)
    retained = list(parent)
    newly_displayed = set()
    protected = max(
        [min(FRONT_CARDS, len(parent)), len(parent) - 2]
        + [i + 1 for i, (a, b) in enumerate(zip(original, parent)) if a != b]
    )
    # Already-complete segment evidence in the protected prefix will survive a tail drop.
    complete = set()
    for card in parent[: max(FRONT_CARDS, len(parent) - 2)]:
        if card.item.memory_id.startswith("segment_"):
            for quote in card.item.quotes[:2]:
                turn = store.get_turn(quote.turn_ref)
                if turn and quote.quote == turn.text:
                    complete.add(turn.ref)
    for i, card in enumerate(parent[:FRONT_CARDS]):
        for j, q in enumerate(card.item.quotes[:2]):
            turn = store.get_turn(q.turn_ref)
            if (
                turn is None
                or turn.ref not in card.item.turn_refs
                or (turn.occurred_at, turn.role, turn.speaker)
                != (q.occurred_at, q.role, q.speaker)
            ):
                continue
            # A parent-selected source segment, including its explicit omission markers, stays intact.
            if q != original[i].item.quotes[j] or not q.quote:
                continue
            if q.quote == turn.text:
                complete.add(turn.ref)
                continue
            if not matches_source(q.quote, turn.text, folded=card.item.memory_id.startswith("stm_")):
                continue
            whole_turn = len(turn.text) <= 500
            if whole_turn:
                if turn.ref in complete:
                    continue
                left, right = 0, len(turn.text)
            else:
                chosen = choose_long(turn.text, qterms, card.item.statement, q.quote)
                if not chosen:
                    continue
                left, right = chosen
            item = retained[i].item
            quotes = list(item.quotes)
            new = turn.text[left:right]
            if (turn.ref, new) in newly_displayed:
                continue
            quotes[j] = replace(q, quote=new)
            statement = item.statement
            if item.memory_id.startswith("stm_"):
                prefix, mark, value = statement.partition(")]: ")
                if not mark or not value.startswith(q.quote):
                    continue
                statement = prefix + mark + new
            proposal = list(retained)
            proposal[i] = replace(
                proposal[i], item=replace(item, quotes=quotes, statement=statement)
            )
            tokens = context_tokens(format_memories_for_reader(proposal))
            while tokens > cap and len(proposal) > protected:
                proposal.pop()
                tokens = context_tokens(format_memories_for_reader(proposal))
            if tokens > cap:
                continue
            retained = proposal
            newly_displayed.add((turn.ref, new))
            if whole_turn:
                complete.add(turn.ref)
    return retained


def localize_quotes(store, query, cards, *, context_cap=None):
    parent = retained_quotes(store, query, cards, context_cap=context_cap)
    cap = (
        context_cap
        if context_cap is not None
        else context_tokens(format_memories_for_reader(cards))
    )
    return expand_front_quotes(store, query, cards, parent, cap)
