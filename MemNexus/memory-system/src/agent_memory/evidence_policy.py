"""Conservative speech-act guard; questions are context, not affirmative evidence."""

import re
from functools import lru_cache

_QUESTION_HEAD = re.compile(
    r"(?i)^(?:is|are|was|were|does|do|did|can|could|who|whom|whose|which|what|why|where|when|how)\b"
)
_DECLARATIVE_START = re.compile(
    r"^(?:(?i:i|you|he|she|it|we|they|there|this|that|these|those)"
    r"(?:['’](?i:m|re|s|ve|d|ll))?\s+\S+"
    r"|(?i:the|a|an|my|your|his|her|its|our|their)\s+\S+\s+\S+"
    r"|[A-Z][\w'’.-]*\s+\S+)"
)
_SCOPE_HEAD = re.compile(r"(?i)^(?:if|unless|whether|provided|assuming|supposing)\b")
# These are grammatical scope operators, not entities, answer types or benchmark
# phrases. A clipped positive substring cannot silently discard its operator.
_SCOPE_OPERATOR = re.compile(
    r"(?i)\b(?:if|unless|whether|not(?!\s+only\b)|never|no|without|cannot)\b|\b\w+n['’]t\b"
)
_CONDITIONAL_OPERATOR = re.compile(r"(?i)\b(?:if|unless|whether)\b")
_SHARED_PREDICATE_HEAD = re.compile(
    r"(?i)^(?:am|is|are|was|were|have|has|had|do|does|did|can|could|will|would|shall|should|may|might|must)\b"
)
# Finite past/auxiliary predicates distinguish an independent clause from an
# appositional noun phrase. This is a local boundary cue, not entailment.
_FINITE_PREDICATE = (
    r"(?:[a-z]+ed|was|were|is|are|am|has|have|had|did|does|got|took|fell|went|"
    r"came|saw|said|made|gave|won|knew|bought|found|felt|left|lost|met|read|ran)\b"
)
_FINITE_CLAUSE = re.compile(
    r"(?i)^(?:(?:i|you|he|she|it|we|they|there)(?:['’](?:m|re|s|ve|d|ll))?\s+"
    # Require a lexical subject, not a number/unit fragment such as "10 AM".
    # Otherwise a time in "not 9 AM but 10 AM" looks like a subject plus "am"
    # and loses the correction's shared predicate when the clause is split.
    r"|(?:(?:the|a|an|my|your|his|her|its|our|their)\s+)?(?:[^\W\d_][\w'’-]*\s+){1,4})"
    + _FINITE_PREDICATE
)
_SPEAKER_LABEL = re.compile(r"^[A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*){0,2}:\s*")


def _unlabel(text: str) -> str:
    """Ignore a transcript speaker label for grammar, retaining source offsets."""
    text = _SPEAKER_LABEL.sub("", text, count=1)
    return re.sub(r"^\[Image:[^\]\r\n]*\]\s*", "", text, count=1)


def _declarative_start(text: str) -> bool:
    return bool(_DECLARATIVE_START.match(_unlabel(text)) or _FINITE_CLAUSE.match(_unlabel(text)))


@lru_cache(maxsize=4096)
def _sentence_spans_cached(text: str) -> tuple[tuple[int, int], ...]:
    spans = []
    start = 0
    for boundary in re.finditer(r"[。！？!?；;\n]+|\.(?=\s+[A-Za-z\"“])", text):
        if boundary.group() == "." and re.search(
            r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|e\.g|i\.e)$|\b(?:[A-Z]\.)*[A-Z]$", text[:boundary.start()]
        ):
            continue
        spans.append((start, boundary.end()))
        start = boundary.end()
    spans.append((start, len(text)))
    return tuple((left, right) for left, right in spans if text[left:right].strip())


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    return list(_sentence_spans_cached(text))


@lru_cache(maxsize=4096)
def _clause_spans_cached(text: str) -> tuple[tuple[int, int], ...]:
    """Split only explicit independent-clause boundaries, retaining offsets.

    A terminal request must not erase a preceding independent statement. In
    contrast, a fronted if/when clause cannot be promoted by cutting its comma.
    This deliberately leaves uncertain syntax together for the existing reader.
    """
    spans = []
    for left, right in _sentence_spans_cached(text):
        cursor = left
        for boundary in re.finditer(r",\s*(?:(?:and|but|yet|so)\s+)?|(?<=\s)[-–—]\s+|\s+(?:and|but|yet|so)\s+",
                                    text[left:right], re.IGNORECASE):
            cut, following = left + boundary.start(), left + boundary.end()
            prefix = _unlabel(text[cursor:cut].strip())
            suffix = text[following:right].strip()
            coordinated = bool(re.search(r"\b(?:and|but|yet|so)\b", boundary.group(), re.IGNORECASE))
            independent_prefix = (not _SCOPE_HEAD.match(prefix) and not _QUESTION_HEAD.match(prefix)
                                  and _declarative_start(prefix))
            # Auxiliary inversion at a terminal question boundary is distinct
            # from imperative "Have a nice day"; do not broaden the global head.
            auxiliary_question = bool(re.match(
                r"(?i)^(?:have|has|had|will|would|shall|should|may|might|must)\s+"
                r"(?:i|you|he|she|it|we|they|there)\b", suffix
            ) and suffix.endswith(('?', '？')))
            head = _QUESTION_HEAD.match(suffix)
            # After a comma, relative pronouns (which/who/whom/whose/where/when)
            # introduce a declarative non-restrictive relative clause ("the gym,
            # which is at 6:00 pm.", "my friends, who I met last month, and can
            # you help?"), not an independent question, when the relative clause
            # itself is declarative rather than interrogative.
            rel_clause = re.split(r",\s*(?:and|but|yet|so)\b", suffix, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            rel_body = rel_clause[head.end():].strip() if head else ""
            relative_non_question = bool(
                head
                and head.group().lower() in {'who', 'whom', 'whose', 'which', 'where', 'when'}
                and (
                    not suffix.endswith(('?', '？'))
                    or (
                        not rel_clause.endswith(('?', '？'))
                        and not _AUX_INVERSION.search(rel_clause)
                        and (
                            _DECLARATIVE_START.match(rel_body)
                            or (head.group().lower() == 'which'
                                and bool(re.match(_FINITE_PREDICATE, rel_body, re.IGNORECASE)))
                        )
                    )
                )
            )
            question_suffix = bool(head) and not relative_non_question and (
                suffix.endswith(('?', '？'))
                or bool(_AUX_INVERSION.search(suffix))
            )
            independent_suffix = (question_suffix or auxiliary_question or (coordinated and not head and
                (_declarative_start(suffix) or
                 (_SHARED_PREDICATE_HEAD.match(suffix) and not _CONDITIONAL_OPERATOR.search(prefix)))))
            # Explicit finite clauses can be separated by a dash or a comma
            # splice. Fronted concessions assert both sides; real conditions
            # continue to govern their consequent and must stay attached.
            finite_suffix = not head and bool(
                _FINITE_CLAUSE.match(suffix)
                or (re.match(r"(?i)^(?:i|you|he|she|it|we|they|there)\b", suffix)
                    and _declarative_start(suffix))
            )
            dash = bool(re.fullmatch(r"[-–—]\s+", boundary.group()))
            concession = bool(re.match(r"(?i)^(?:although|(?:even\s+)?though)\b", prefix))
            if not _CONDITIONAL_OPERATOR.search(prefix):
                independent_suffix = independent_suffix or (finite_suffix and (dash or boundary.group().startswith(',')))
                independent_prefix = independent_prefix or (finite_suffix and (dash or concession) and not _SCOPE_HEAD.match(prefix) and not question_only(prefix))
                # A new coordinated conditional does not retroactively govern
                # the already complete first statement ("..., but if ...").
                independent_suffix = independent_suffix or (coordinated and bool(_SCOPE_HEAD.match(suffix)))
            # Consequential coordination requires an explicit independent subject.
            # Do not split purpose clauses ("so that ...") or carry a premise
            # out of a genuinely conditional first clause.
            consequential = bool(re.search(r"\bso\b", boundary.group(), re.IGNORECASE))
            if consequential and (_CONDITIONAL_OPERATOR.search(prefix)
                                  or not _declarative_start(suffix)
                                  or re.match(r"(?i)^that\b", suffix)):
                continue
            if independent_prefix and independent_suffix:
                spans.append((cursor, cut))
                cursor = following
        spans.append((cursor, right))
    return tuple((left, right) for left, right in spans if text[left:right].strip())


def _clause_spans(text: str) -> list[tuple[int, int]]:
    return list(_clause_spans_cached(text))


_EMBEDDED_BACKGROUND_INTRO = re.compile(
    r",\s*(?:(?P<rel>which|where|who|whom)\s+|(?P<causal>considering|given|since|because|as)\s+(?:that\s+)?)",
    re.IGNORECASE,
)
_AUX_INVERSION = re.compile(
    r"(?i)\b(?:am|is|are|was|were|do|does|did|can|could|will|would|shall|should|may|might|must|have|has|had)"
    r"\s+(?:i|you|he|she|it|we|they|there)\b"
)
_INQUIRY_COMPLEMENT = re.compile(r"(?i)\b(?:wonder(?:s|ed|ing)?|ask(?:s|ed|ing)?)\s*$")


def _background_has_condition(prefix: str) -> bool:
    """Keep real conditions; an inquiry's if/whether belongs to its question.

    This only licenses a separately introduced background clause. It never
    turns the content of 'I wonder if ...' itself into an assertion.
    """
    return bool(_SCOPE_HEAD.match(prefix)) or any(
        operator.group().casefold() == "unless"
        or not _INQUIRY_COMPLEMENT.search(prefix[:operator.start()])
        for operator in _CONDITIONAL_OPERATOR.finditer(prefix)
    )


def _embedded_background_spans(text: str, left: int, right: int) -> list[tuple[int, int]]:
    """Recognize a comma-bounded declarative background inside an inquiry.

    Examples:
    - "Can you suggest reminders for my gym sessions, which I usually go to at 7:00 pm?"
    - "Can you recommend exercises, considering I used to play tennis competitively?"

    Pure questions ("Do you think 32 is young?", "Did I go at 7:00 pm?") and
    conditional/hypothetical clauses ("if I played", "whether I go") remain
    strictly non-assertoric.
    """
    sentence = text[left:right]
    # Strip trailing interrogative punctuation when checking clause body.
    body_end = right
    while body_end > left and text[body_end - 1] in " \t\r\n?？":
        body_end -= 1
    if body_end <= left:
        return []
    spans = []
    for match in _EMBEDDED_BACKGROUND_INTRO.finditer(text[left:body_end]):
        prefix = text[left : left + match.start()].strip()
        if not prefix or _background_has_condition(prefix):
            continue
        clause_start = left + (match.start("rel") if match.group("rel") else match.end())
        clause_body = text[left + match.end() : body_end].strip()
        if (
            not clause_body
            or _QUESTION_HEAD.match(clause_body)
            or _SCOPE_HEAD.match(clause_body)
            or _CONDITIONAL_OPERATOR.search(clause_body)
            or _AUX_INVERSION.search(clause_body)
            or not (_DECLARATIVE_START.match(clause_body)
                    or (match.group("rel") == "which" and re.match(_FINITE_PREDICATE, clause_body, re.IGNORECASE)))
        ):
            continue
        # Only recognize first-person or explicit subject-predicate self-reports
        # after the comma; do not promote a second question or bare noun phrase.
        if re.search(r"[?？]", text[clause_start:body_end]):
            continue
        spans.append((clause_start, body_end))
        break
    return spans


@lru_cache(maxsize=4096)
def _source_assertion_spans_cached(text: str) -> tuple[tuple[int, int], ...]:
    spans = []
    for left, right in _clause_spans_cached(text):
        if not question_only(text[left:right].strip()):
            spans.append((left, right))
        else:
            spans.extend(_embedded_background_spans(text, left, right))
    # Use the whole sentence to retain a relative clause's antecedent: the
    # independent-clause splitter may already have cut at its comma. Indirect
    # inquiries can end in a full stop; their background has its own scope too.
    for left, right in _sentence_spans_cached(text):
        spans.extend(_embedded_background_spans(text, left, right))
    return tuple(dict.fromkeys(spans))


def source_assertion_spans(text: str) -> list[tuple[int, int]]:
    """Original offsets of statements, including qualified/negative statements.

    These spans describe speech acts, not truth or entailment. Call
    ``assertion_supported`` on a selected quote before using a clipped span.
    """
    return list(_source_assertion_spans_cached(text))


@lru_cache(maxsize=4096)
def _source_assertion_scopes_cached(text: str) -> tuple[tuple[int, int, tuple[tuple[int, int, str], ...]], ...]:
    scopes = []
    padding = " \t\r\n.,;:!?。；：！？"
    for left, right in _source_assertion_spans_cached(text):
        while left < right and text[left] in padding:
            left += 1
        while right > left and text[right - 1] in padding:
            right -= 1
        if left == right:
            continue
        operators = tuple(
            (left + match.start(), left + match.end(),
             'conditional' if _CONDITIONAL_OPERATOR.fullmatch(match.group()) else 'negative')
            for match in _SCOPE_OPERATOR.finditer(text[left:right])
        )
        scopes.append((left, right, operators))
    return tuple(scopes)


def source_assertion_scopes(text: str) -> list[dict]:
    """Non-textual provenance: source offsets and grammatical operator ranges.

    Consumers may translate every offset into a displayed fragment's coordinate
    system, including negative offsets for a clipped qualifier. No raw neighbor
    content is carried into API responses or receipts by this representation.
    """
    return [
        {
            'start': left,
            'end': right,
            'operators': [{'start': s, 'end': e, 'kind': kind} for s, e, kind in operators],
        }
        for left, right, operators in _source_assertion_scopes_cached(text)
    ]


def assertion_span_supported(scopes: list[dict], start: int, end: int) -> bool:
    """Apply the same source-scope policy to offsets without carrying source text."""
    if end <= start:
        return False
    for scope in scopes:
        if min(end, scope['end']) <= max(start, scope['start']):
            continue
        # Later negative adjuncts do not negate an earlier main clause. An
        # if/unless condition can govern either side and cannot be discarded.
        operators = (operator for operator in scope['operators']
                     if operator['start'] < end or operator['kind'] == 'conditional')
        if all(start <= operator['start'] and end >= operator['end'] for operator in operators):
            return True
    return False


def assertion_supported(source_text: str, quote: str, *,
                        start: int | None = None, end: int | None = None) -> bool:
    """Whether a literal quote preserves an asserting source's speech-act scope.

    Broad quotes may include context plus an assertion. A subquote is evaluated
    only at its own original location, never licensed by another sentence in the
    event. All ambiguous literal occurrences must qualify unless exact source
    coordinates disambiguate them. This is not a claim-entailment classifier.
    """
    if not quote or (start is None) != (end is None):
        return False
    if start is not None:
        if start < 0 or end <= start or source_text[start:end] != quote:
            return False
        occurrences = [(start, end)]
    else:
        occurrences = []
        offset = source_text.find(quote)
        while offset >= 0:
            occurrences.append((offset, offset + len(quote)))
            offset = source_text.find(quote, offset + 1)
    if not occurrences:
        return False
    scopes = source_assertion_scopes(source_text)
    return all(assertion_span_supported(scopes, left, right) for left, right in occurrences)


def listed_label_supported(text: str, quote: str, predicate: str, value: str, *,
                           start: int | None = None, end: int | None = None) -> bool:
    """A verbatim named outline label is data, not its proposed factual answer."""
    if quote.strip() != value.strip() or not re.search(
        r'\b(?:titles?|topics?|headings?|names?)\b|标题|主题|话题|名称',
        predicate.replace('_', ' '), re.IGNORECASE,
    ):
        return False
    if (start is None) != (end is None):
        return False
    if start is not None:
        if start < 0 or end <= start or text[start:end] != quote:
            return False
        locations = [(start, end)]
    else:
        locations = [(match.start(), match.end()) for match in re.finditer(re.escape(quote), text)]
    for quote_start, quote_end in locations:
        line_start = text.rfind('\n', 0, quote_start) + 1
        line_end = text.find('\n', quote_end)
        line = text[line_start:line_end if line_end >= 0 else len(text)].strip()
        if re.match(r'^(?:[-*+]\s|\d+[.)]\s|#{1,6}\s|\||(?:topic|title|heading|name)\s*\d*\s*:)',
                    line, re.IGNORECASE):
            continue
        if (line == quote and len(text.splitlines()) > 1
                and re.search(r'\b(?:titles?|topics?|headings?)\b|标题|主题|话题', predicate, re.IGNORECASE)
                and re.match(r'^(?:how|where|when|what)\s+to\b', line, re.IGNORECASE)
                and '?' not in line and '？' not in line):
            continue
        return False
    return bool(locations)


def _fronted_declarative(clause: str) -> bool:
    """Recognize an explicit adjunct/main-clause boundary, not just a WH word.

    ``When I arrived, I called`` asserts a fact, unlike ``When did I arrive``
    or ``When I arrived, who called``. Without a comma or recognizable subject
    starts, keep the existing conservative classification of ambiguous WH text.
    This is speech-act recognition, not a parser or a claim-truth test.
    """
    match = re.match(r"(?i)^(?:when|where)\s+(.+?),\s*(.+)$", clause)
    if not match:
        return False
    adjunct, main = match.groups()
    return bool(
        not _QUESTION_HEAD.match(adjunct)
        and len(adjunct.split()) >= 2
        and not _QUESTION_HEAD.match(main) and _declarative_start(main)
    )


def explicit_persistence_request(text: str) -> bool:
    if question_only(text) or re.search(r"(?:不要|无需|不用|不必).{0,20}(?:记住|保存|长期)", text):
        return False
    return bool(
        re.search(
            r"请.{0,80}(?:记住|保存|长期记忆)|(?:存入|保存到|加入)(?:长期)?记忆|(?:作为|设为)长期规则|跨会话记住|长期保存",
            text,
        )
    )


@lru_cache(maxsize=4096)
def question_only(text: str) -> bool:
    # English statements followed by questions must remain usable evidence.
    # Split full stops while preserving decimals and common abbreviations.
    clauses = [text[left:right].strip() for left, right in _sentence_spans_cached(text)]
    if not clauses:
        return False

    def question(clause):
        value = _unlabel(clause.rstrip("。；;！! "))
        head = _QUESTION_HEAD.match(value)
        # Subject-ellipsis reports such as "Was very nervous yesterday." do
        # not become questions solely because they start with an auxiliary.
        auxiliary_ellipsis = bool(
            head and head.group().lower() in {'was', 'were'}
            and re.match(r"(?i)^(?:very|really|quite|rather|pretty|super|too|so)\s+\w+", value[head.end():].lstrip())
        )
        return bool(
            value.endswith(("?", "？", "吗", "么", "呢"))
            or re.search(r"是不是|是否|能否|有没有|为什么|怎么办|谁是|什么是", value)
            or (head and not auxiliary_ellipsis and not _fronted_declarative(value))
        )

    return all(question(clause) for clause in clauses)


def source_sentence_spans(text: str) -> list[dict]:
    """Context boundaries for reader interpretations, without a truth label.

    Include interrogatives and hypotheses. A consumer may interpret a premise
    inside them only while retaining the surrounding sentence, not by clipping
    away its operators. Offsets can be transported without leaking source text.
    """
    result = []
    for left, right in _sentence_spans(text):
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if left < right:
            result.append({'start': left, 'end': right})
    return result

