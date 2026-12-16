"""Lean reader (~1,100-char prompt) + helpful (non-jailer) deterministic calculator for DeftMem-v2."""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

from .llm_client import MeteredLLMClient, extract_json_payload
from .models import AnswerResult, RetrievedMemory, format_memories_for_reader
from .store import DeftMemStore

READER_SYSTEM = (
    "You are a precise memory Q&A assistant. Answer concisely based ONLY on the provided memories and quotes. "
    "Return valid JSON only."
)

WORD_NUMBERS = {
    "one": Decimal(1), "two": Decimal(2), "three": Decimal(3), "four": Decimal(4),
    "five": Decimal(5), "six": Decimal(6), "seven": Decimal(7), "eight": Decimal(8),
    "nine": Decimal(9), "ten": Decimal(10), "eleven": Decimal(11), "twelve": Decimal(12),
    "half": Decimal("0.5"), "a week": Decimal(7), "week-long": Decimal(7), "one week": Decimal(7),
    "two weeks": Decimal(14), "fortnight": Decimal(14),
}


def question_date_line(as_of: str | None) -> str:
    if not as_of:
        return ""
    line = f"Question Date (as_of): {as_of}"
    match = re.match(r"^(\d{4})([-/])(\d{2})\2(\d{2})(?=$|[ T])", as_of)
    if not match:
        return line + "\n"
    try:
        day = date(int(match[1]), int(match[3]), int(match[4]))
        monday = day - timedelta(days=day.weekday() + 7)
    except (ValueError, OverflowError):
        return line + "\n"
    weekdays = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    yesterday = day - timedelta(days=1)
    preceding = ",".join(
        f"{name[:3]}={day - timedelta(days=(day.weekday() - index) % 7 or 7)}"
        for index, name in enumerate(weekdays)
    )
    return (f"{line} ({weekdays[day.weekday()]}; yesterday={yesterday} {weekdays[yesterday.weekday()]}; "
            f"prior {preceding}; prev week={monday}..{monday + timedelta(days=6)})\n")


def _scoped_reader_hint(question: str) -> str:
    if "\nChoose exactly one option" in question:
        return ""
    if re.search(r"\bhow many (?:times|occasions|events)\b", question, re.I):
        return " For each event, check who acted and whether the question asks about plans or completed actions."
    if (re.search(r"\b(?:average|mean|percentage|percent|ratio|proportion)\b", question, re.I)
            and re.match(r"^(?:what(?:'s| is| was| percent(?:age)?| proportion| ratio)|how (?:large|much)|calculate|compute|find)\b", question.strip(), re.I)):
        return " Bind each number to its subject and unit before answering; distinguish numerator and denominator."
    return ""


def build_reader_prompt(
    question: str,
    retrieved: list[RetrievedMemory],
    *,
    as_of: str | None = None,
    enable_quotes: bool = True,
    enable_calculator: bool = True,
    request_lookup: bool = False,
) -> str:
    ctx = format_memories_for_reader(retrieved, enable_quotes=enable_quotes)
    as_of_line = question_date_line(as_of)
    calc_rule = (
        "4. Only to delegate a numeric sum or elapsed duration, set use_calc=true and supply calc with sourced operands:\n"
        '   - sum: {"op":"sum","unit":"$|days|hours|...","items":[{"id":"M1","val":"500"},{"id":"M2","val":"1200"}]}\n'
        '   - date_diff: {"op":"date_diff","unit":"days|weeks|months|years","start":{"id":"M1","date":"YYYY-MM-DD or today"},"end":{"id":"M2 or as_of","date":"YYYY-MM-DD or today"}}\n'
        "   Otherwise set `calc` to null.\n"
        if enable_calculator
        else "4. Set `calc` to null.\n"
    )
    lookup = (" Give your best answer now. Set lookup_query to null if sufficient. If a specific fact is missing, fill lookup_query "
              "with a short search phrase for that fact." if request_lookup else "")
    lookup_field = ', "lookup_query": null' if request_lookup else ""
    scope_hint = _scoped_reader_hint(question) if enable_calculator and not request_lookup else ""
    return f"""Answer the user's question using ONLY the memories below.

{as_of_line}Question: {question}

Memories:
{ctx}

Guidelines:
1. First reason briefly across the memories, then output a VERY CONCISE short phrase answer containing ONLY the core answer words (no full-sentence wrapper; e.g. "Running", "13 August", "beach, mountains, forest"; format dates as "DD Month YYYY" or "Month YYYY" or "YYYY" matching the known precision).
2. Connect related memories naturally (including reasonable common-sense inference for open/preference questions). Keep person roles accurate, and distinguish current ACTIVE states from SUPERSEDED states or future plans when relevant.{scope_hint}
3. Only output "Not mentioned in the conversation" if the memories contain NO relevant evidence to answer or infer the requested information (e.g. asks about a person/event that never occurred).{lookup}
{calc_rule}
Return ONLY valid JSON:
{{
  "reasoning": "1-2 concise sentences",
  "answer": "Concise direct answer",
  "evidence_ids": ["M1"],
  "use_calc": false, "calc": null{lookup_field}
}}"""


def _parse_date_str(raw: str, anchor_str: str | None = None) -> date | None:
    s = (raw or "").strip()
    if not s:
        return None
    low = s.lower()
    anchor = _parse_iso_or_english_date(anchor_str or "")
    if anchor is not None:
        if low in {"today", "this day", "now", "as_of"}:
            return anchor
        if low == "yesterday":
            return anchor - timedelta(days=1)
        if low == "tomorrow":
            return anchor + timedelta(days=1)
        m_ago = re.fullmatch(r"(\d+)\s+days?\s+ago", low)
        if m_ago:
            return anchor - timedelta(days=int(m_ago.group(1)))
        m_w = re.fullmatch(r"(\d+)\s+weeks?\s+ago", low)
        if m_w:
            return anchor - timedelta(days=7 * int(m_w.group(1)))
    return _parse_iso_or_english_date(s, default_year=anchor.year if anchor else None)


def _parse_iso_or_english_date(s: str, default_year: int | None = None) -> date | None:
    if not s:
        return None
    m_iso = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", s)
    if m_iso:
        try:
            return date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
        except ValueError:
            return None
    # e.g. "7 May 2023" or "May 7, 2023" or "January 10"
    months = {
        "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
        "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
        "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9, "october": 10,
        "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
    }
    m1 = re.search(r"\b(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})\b", s)
    if m1 and m1.group(2).lower() in months:
        try:
            return date(int(m1.group(3)), months[m1.group(2).lower()], int(m1.group(1)))
        except ValueError:
            return None
    m2 = re.search(r"\b([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", s)
    if m2 and m2.group(1).lower() in months:
        try:
            return date(int(m2.group(3)), months[m2.group(1).lower()], int(m2.group(2)))
        except ValueError:
            return None
    if default_year is not None:
        m3 = re.search(r"\b([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?\b", s)
        if m3 and m3.group(1).lower() in months:
            try:
                return date(default_year, months[m3.group(1).lower()], int(m3.group(2)))
            except ValueError:
                return None
    return None


NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
APPROX = r"(?:\b(?:about|around|roughly|approximately)\b|~)"
CURRENCY = {"$", "usd", "dollar", "dollars"}


def _sum_draft(answer: str, unit: str):
    if unit != "$" and not re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+){0,3}", unit):
        return None
    prefix = r"\$?\s*" if unit.lower() in CURRENCY else ""
    suffix = (
        r"(?:\s*(?:USD|dollars?))?" if unit.lower() in CURRENCY else rf"(?:\s+{re.escape(unit.rstrip('s'))}s?)?"
    )
    pattern = rf"(?P<approx>{APPROX})?\s*{prefix}(?P<num>{NUMBER}){suffix}(?:\s*\((?P<terms>{NUMBER}(?:\s*\+\s*{NUMBER})+)\))?"
    return re.fullmatch(pattern, answer.strip(), re.I)


def _clear_measure(text, start, end):
    left = text[:start]
    right = text[end:]
    clause = re.split(r"[.!?;\n]", left)[-1]
    if re.search(
        r"\b(?:if|unless|might|would|never|not|without|instead|before|after)\b|n['’]t\b|\w['’]s\s+\w",
        clause,
        re.I,
    ):
        return False
    if re.search(
        r"(?:\b(?:at (?:least|most)|up to|over|under|more than|less than|between)|\d\s*[-–—/])\s*$", left, re.I
    ):
        return False
    return not re.match(r"\s*(?:/|\bper\b|\beach\b|\bto\s+\d|[-–—]\s*\d)", right, re.I)


def _quote_amounts(text: str, unit: str):
    if unit.lower() in CURRENCY:
        pattern = (
            rf"\$\s*(?P<prefix>{NUMBER})(?!\w|[.,]\d)|(?<![\w.,-])(?P<suffix>{NUMBER})\s*(?:dollars?|USD)\b"
        )
    else:
        pattern = rf"(?<![\w.,-])(?P<suffix>{NUMBER})(?:\s+|-){re.escape(unit.rstrip('s'))}s?\b"
    for m in re.finditer(pattern, text, re.I):
        name = "suffix" if m["suffix"] else "prefix"
        qualifier = re.search(APPROX + r"\s*$", text[: m.start()], re.I)
        # A bound, range, rate or relative change supplies a different operand.
        if not _clear_measure(text, m.start(), m.end()):
            continue
        yield Decimal(m[name].replace(",", "")), m.start(name), m.end(name), bool(qualifier)
    if unit.lower() in {"day", "days"}:
        # The attributive duration has a unit; a bare "a week" may express frequency.
        for m in re.finditer(r"\bweek-long\b", text, re.I):
            if _clear_measure(text, m.start(), m.end()):
                yield Decimal(7), m.start(), m.end(), bool(re.search(APPROX + r"\s*$", text[: m.start()], re.I))


def _parent_sum_covered(cards, unit, selected, items):
    """Check the old all-displays condition only before correcting a different number."""
    number = r"(?<![\w.,-])(-?\d+(?:,\d{3})*(?:\.\d+)?)(?![\d.,]\d)"
    if unit.lower() in {"$", "usd", "dollars"}:
        patterns = (r"\$\s*" + number, number + r"\s*(?:dollars?|USD)\b")
    else:
        patterns = (number + r"[-\s]*" + re.escape(unit.lower().rstrip("s")) + r"s?\b",)
    original = {}
    for mid, memory in cards.items():
        original[mid] = set()
        for quote in memory.item.quotes[:2]:
            amounts = {Decimal(x.replace(",", "")) for p in patterns for x in re.findall(p, quote.quote, re.I)}
            if unit.lower() in {"day", "days"} and re.search(
                r"\b(?:week-long|one week|a week)\b", quote.quote, re.I
            ):
                amounts.add(Decimal(7))
            keys = {(quote.turn_ref, n) for n in amounts}
            if keys - selected:
                return False
            original[mid].update(keys)
    return all(
        {ref for ref, n in original[item["id"]] if n == Decimal(item["val"])} == {item["turn_ref"]}
        for item in items
    )


def _numeric_draft(answer: str, unit: str) -> bool:
    if not unit:
        return False
    if unit.lower() in {"$", "usd", "dollars"}:
        return bool(re.fullmatch(r"\$?\s*-?\d[\d,]*(?:\.\d+)?(?:\s*(?:USD|dollars?))?", answer, re.I))
    return bool(re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?(?:\s+" + re.escape(unit.rstrip("s")) + "s?)?", answer, re.I))


def _format_decimal(d: Decimal) -> str:
    if d == d.to_integral_value():
        return f"{int(d):,}" if abs(d) >= 1000 else str(int(d))
    return f"{d.normalize():f}"


def execute_deterministic_calc(
    calc: dict[str, Any] | None,
    by_display_id: dict[str, RetrievedMemory],
    *,
    as_of: str | None = None,
    draft: str | None = None,
    cited_ids: list[str] | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Verify operands against retrieved memories and compute exact sum / count / date_diff."""
    if not isinstance(calc, dict):
        return None, None
    op = str(calc.get("op") or "").strip().lower()
    unit = str(calc.get("unit") or "").strip()

    if op == "sum":
        items = calc.get("items")
        if not isinstance(items, list) or len(items) < 2:
            return None, None
        total = Decimal(0)
        verified_items = []
        if not unit:
            return None, None
        parsed = _sum_draft(draft, unit) if draft is not None else None
        if draft is not None and parsed is None:
            return None, None
        used = set()
        approximate = bool(parsed and parsed["approx"])
        for entry in items:
            if not isinstance(entry, dict):
                return None, None
            mid = str(entry.get("id") or "")
            raw = str(entry.get("val", "")).strip().lower()
            try:
                num = WORD_NUMBERS[raw] if raw in WORD_NUMBERS else Decimal(raw.replace(",", ""))
            except InvalidOperation:
                return None, None
            if (
                not num.is_finite()
                or mid not in by_display_id
                or cited_ids is not None
                and mid not in cited_ids
            ):
                return None, None
            bindings = [
                (q, start, end, approx)
                for q in by_display_id[mid].item.quotes[:2]
                for val, start, end, approx in _quote_amounts(q.quote, unit)
                if val == num and q.turn_ref
            ]
            if len(bindings) != 1:
                return None, None
            quote, start, end, approx = bindings[0]
            # The stored quote provides a local offset. Different displays of a turn may
            # begin at different offsets, so also reject a repeated value on that turn.
            if (quote.turn_ref, num) in used:
                return None, None
            used.add((quote.turn_ref, num))
            approximate |= approx
            total += num
            verified_items.append(
                {
                    "id": mid,
                    "val": str(num),
                    "turn_ref": quote.turn_ref,
                    "quote": quote.quote,
                    "start": start,
                    "end": end,
                    "approximate": approx,
                }
            )
        if parsed:
            # For newly admitted formats or partial selections, confirming the
            # draft is safe; changing its numeric value needs the parent's gate.
            if Decimal(parsed["num"].replace(",", "")) != total:
                if not _numeric_draft(draft, unit) or not _parent_sum_covered(
                    by_display_id, unit, used, verified_items
                ):
                    return None, None
            if parsed["terms"]:
                formula = Counter(Decimal(n.strip().replace(",", "")) for n in parsed["terms"].split("+"))
                if formula != Counter(Decimal(x["val"]) for x in verified_items):
                    return None, None
        num_str = _format_decimal(total)
        if unit in {"$", "USD", "usd"}:
            out = f"${num_str}"
        elif unit:
            out = f"{num_str} {unit}"
        else:
            out = num_str
        if approximate:
            out = "about " + out
        return out, {"op": "sum", "total": out, "items": verified_items, "approximate": approximate}

    if op == "date_diff":
        start_obj = calc.get("start")
        end_obj = calc.get("end")
        if not isinstance(start_obj, dict) or not isinstance(end_obj, dict):
            return None, None

        def resolve_endpoint(obj: dict[str, Any]) -> date | None:
            eid = str(obj.get("id") or "").strip()
            raw_d = str(obj.get("date") or "").strip()
            if eid == "as_of" and raw_d.lower() in {"today", "as_of"}:
                return _parse_date_str(as_of or "")
            rm = by_display_id.get(eid)
            if rm is None or (cited_ids is not None and eid not in cited_ids):
                return None
            for quote in rm.item.quotes[:2]:
                target = _parse_date_str(raw_d, quote.occurred_at)
                if not target:
                    continue
                if raw_d.lower() == "today" and re.search(r"\btoday\b", quote.quote, re.I) and rm.item.event_time == target.isoformat():
                    return target
                for token in re.findall(r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2} [A-Za-z]+,? \d{4}|[A-Za-z]+ \d{1,2}(?:st|nd|rd|th)?(?:,? \d{4})?)\b", quote.quote):
                    if _parse_date_str(token, quote.occurred_at) == target:
                        return target
            return None

        d1 = resolve_endpoint(start_obj)
        d2 = resolve_endpoint(end_obj)
        if d1 is None or d2 is None:
            return None, None
        days = abs((d2 - d1).days)
        u_low = unit.lower()
        if u_low not in {"day", "days", "week", "weeks", "month", "months", "year", "years"}:
            return None, None
        if "week" in u_low:
            w = Decimal(days) / Decimal(7)
            val_str = str(int(w)) if days % 7 == 0 else f"{days / 7:.1f}".rstrip("0").rstrip(".")
            out = f"{val_str} weeks"
        elif "month" in u_low:
            months = round(days / 30.4375)
            out = f"{months} months"
        elif "year" in u_low:
            years = round(days / 365.25)
            out = f"{years} years"
        else:
            out = f"{days} days"
        return out, {"op": "date_diff", "start": d1.isoformat(), "end": d2.isoformat(), "days": days, "result": out}

    return None, None


def _recover_reader_object(reply: str) -> dict[str, Any] | None:
    """Accept one complete object followed only by redundant JSON closers."""
    def unique_object(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    def invalid_constant(value):
        raise ValueError(value)

    raw = reply.strip(" \t\r\n")
    decoder = json.JSONDecoder(object_pairs_hook=unique_object, parse_constant=invalid_constant)
    try:
        obj, end = decoder.raw_decode(raw)
    except (ValueError, RecursionError):
        return None
    tail = raw[end:]
    if isinstance(obj, dict) and tail and not tail.strip("}] \t\r\n"):
        return obj
    return None


class DeftMemReader:
    def __init__(self, store: DeftMemStore, llm: MeteredLLMClient) -> None:
        self.store = store
        self.llm = llm

    def answer(
        self,
        question: str,
        *,
        model: str,
        as_of: str | None = None,
        top_k: int = 24,
        enable_versioning: bool = True,
        enable_quotes: bool = True,
        enable_calculator: bool = True,
        enable_ltm: bool = True,
        enable_stm_fallback: bool = True,
        stm_k: int = 3,
        request_lookup: bool = False,
        use_local_context: bool = True,
        context_cap: int | None = None,
        supplement: bool = True,
    ) -> AnswerResult:
        retrieved = self.store.retrieve(
            question,
            top_k=top_k,
            enable_versioning=enable_versioning,
            enable_ltm=enable_ltm,
            enable_stm_fallback=enable_stm_fallback,
            stm_k=stm_k,
            as_of=as_of,
            enable_quotes=enable_quotes,
            use_local_context=use_local_context,
            context_cap=context_cap,
            supplement=supplement,
        )
        if not retrieved:
            return AnswerResult(
                answer="Not mentioned in the conversation",
                reasoning="No relevant memories found.",
                evidence_ids=[],
                abstained=True,
            )

        prompt = build_reader_prompt(
            question,
            retrieved,
            as_of=as_of,
            enable_quotes=enable_quotes,
            enable_calculator=enable_calculator, request_lookup=request_lookup,
        )
        by_display_id = {rm.display_id: rm for rm in retrieved}

        reply, meta = self.llm.chat(
            model=model,
            messages=[
                {"role": "system", "content": READER_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            stage="qa",
            max_tokens=700,
            temperature=0.0,
        )

        try:
            recovered = False
            try:
                data = extract_json_payload(reply)
                if not isinstance(data, dict):
                    raise ValueError("Reader JSON is not an object")
            except ValueError:
                data = None if meta.get("finish_reason") == "length" else _recover_reader_object(reply)
                if data is None:
                    raise
                recovered = True
            if not isinstance(data.get("answer"), str) or not data["answer"].strip():
                raise ValueError("empty_or_invalid_answer")
            reasoning = str(data.get("reasoning") or "").strip()
            answer = str(data.get("answer") or "").strip()
            ev_ids = [str(x).strip() for x in (data.get("evidence_ids") or []) if str(x).strip() in by_display_id]
            calc_obj = data.get("calc") if enable_calculator else None
            if recovered:
                logging.getLogger(__name__).info("Recovered reader JSON with redundant closing delimiters")
        except Exception as exc:
            # Graceful fallback: never crash to empty string if reply has readable text
            return AnswerResult(
                answer="",
                reasoning="",
                evidence_ids=[],
                tech_error=f"validation_error: {exc}",
                prompt_chars=len(prompt),
                prompt_tokens=meta["prompt_tokens"],
                completion_tokens=meta["completion_tokens"],
                latency_s=meta["latency_s"],
                raw_reply=reply,
            )

        calc_applied = False
        calc_detail = None
        if enable_calculator and data.get("use_calc") is True and isinstance(calc_obj, dict):
            op = str(calc_obj.get("op") or "").strip().lower()
            if op == "sum" and enable_quotes:
                computed, detail = execute_deterministic_calc(
                    calc_obj, by_display_id, draft=answer, cited_ids=ev_ids
                )
            elif op == "date_diff" and enable_quotes and _numeric_draft(answer, str(calc_obj.get("unit") or "")):
                computed, detail = execute_deterministic_calc(calc_obj, by_display_id, as_of=as_of, cited_ids=ev_ids)
            else:
                computed, detail = None, None
            if computed is not None:
                answer = computed
                calc_applied = True
                calc_detail = detail

        abstained = (
            not answer
            or "not mentioned" in answer.lower()
            or "no information" in answer.lower()
            or "not enough information" in answer.lower()
        )
        if not answer:
            answer = "Not mentioned in the conversation"
            abstained = True

        return AnswerResult(
            answer=answer,
            reasoning=reasoning,
            evidence_ids=ev_ids,
            calc_applied=calc_applied,
            calc_detail=calc_detail,
            abstained=abstained,
            tech_error=None,
            prompt_chars=len(prompt),
            prompt_tokens=meta["prompt_tokens"],
            completion_tokens=meta["completion_tokens"],
            latency_s=meta["latency_s"],
            raw_reply=reply,
        )
