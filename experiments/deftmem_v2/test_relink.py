from copy import deepcopy
from dataclasses import replace
from contextlib import closing
import json
import pytest
from experiments.deftmem_v2.writer import _relink,DeftMemWriter
from experiments.deftmem_v2.store import DeftMemStore
from experiments.deftmem_v2.models import Turn
a=Turn('sid',1,'1','Lee','user','May 1','The parcel was delivered. Hi.')
b=replace(a,turn_id=2,speaker='Pat',role='assistant',text='I sent two cups. Hi.')
c=replace(a,turn_id=3,text='How much?')
def candidate(*args):
    return dict(statement='Pat sent two cups.',turn_refs=[r for r,q in args],quotes=[dict(turn_ref=r,quote=q) for r,q in args])
def test_good():
    x=candidate((a.ref,'parcel'),('wrong','two cups'))
    before=deepcopy(x)
    y=_relink(x,[a,b])
    assert y['turn_refs']==[a.ref,b.ref] and x==before
    assert [q['turn_ref'] for q in y['quotes']]==y['turn_refs']
@pytest.mark.parametrize('x',[
    {},candidate(('x','Hi.')),candidate(('x','red')),candidate(('x','sent'),('y','cups')),
    candidate(('x','sent'),('x','cups')),candidate(('x','')),candidate(('x','unknown')),
    candidate(('x','two cups'),(b.ref,'parcel')),dict(candidate(('x','parcel')),supersedes_id='old'),
    dict(candidate(('x','parcel')),quotes=[dict(turn_ref='x',quote='parcel',speaker='Pat')]),
    dict(candidate(('x','parcel')),quotes=[]),dict(candidate(('x','parcel')),turn_refs=[[]])])
def test_invalid(x):
    assert _relink(x,[a,b]) is None
def test_precedence():
    class Client:
        def chat(self,**kw):
            first='parcel' in kw['messages'][-1]['content']
            raw=candidate(('bad' if first else b.ref,'cups' if first else 'two cups'))
            if not first:raw['event_time']='May 1'
            return json.dumps(dict(memories=[raw])),{}
    with closing(DeftMemStore(':memory:')) as db:
        w=DeftMemWriter(db,Client(),window_size=2,overlap=1)
        cards=w.ingest_session([a,b,c])
        assert w.relinks_resolved==1 and w.candidates_relinked==0
        assert len(cards)==1 and cards[0].event_time=='May 1' and len(cards[0].quotes)==1
        assert cards[0].quotes[0].quote=='two cups'
