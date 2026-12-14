"""A date calculation can only use visible, cited anchors."""
import json

import pytest
from experiments.deftmem_v2.models import QuoteAnchor, RetrievedMemory, MemoryItem
from experiments.deftmem_v2.reader import DeftMemReader


@pytest.mark.parametrize("quotes,ids,expected", [
    (True, ["M1", "M2"], "10 days"),
    (False, ["M1", "M2"], "8 days"),
    (True, ["M1"], "8 days"),
    (True, [], "8 days"),
])
def test_dates_require_visible_cited_evidence(quotes, ids, expected):
    dates = ["2024-02-21", "2024-03-02"]
    cards = []
    for i, date in enumerate(dates, 1):
        anchor = QuoteAnchor(f"S1:T{i}", "Lee", "user", date, f"On {date} I visited.")
        item = MemoryItem(str(i), "episode", "Lee visited.", quotes=[anchor])
        cards.append(RetrievedMemory(item, 1.0, f"M{i}"))

    class Offline:
        def retrieve(self, *args, **kwargs):
            return cards

        def chat(self, **kwargs):
            calc = dict(op="date_diff", unit="days", start=dict(id="M1", date=dates[0]),
                        end=dict(id="M2", date=dates[1]))
            answer = dict(answer="8 days", use_calc=True, calc=calc, evidence_ids=ids)
            return json.dumps(answer), dict(model="offline", prompt_tokens=1, completion_tokens=1, latency_s=0)

    result = DeftMemReader(Offline(), Offline()).answer(
        "How many days apart?", model="offline", as_of=dates[1], enable_quotes=quotes)
    assert not result.tech_error
    assert result.answer == expected
