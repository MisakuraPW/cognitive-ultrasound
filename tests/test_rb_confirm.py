import pytest
from cognitive_ultrasound.rb_confirm import pair,KEYS,STRATA

def test_case_weights_and_sign():
    rows=[dict(case=i,arm=a,**{k:i+(a=="a") for k in KEYS}) for i in range(400) for a in ("a","b")]
    pairs=pair(rows,[("a","b")])
    assert {p["n"] for p in pairs}=={96,104,200,296,304,400}
    assert all(p["delta"]==p["lo"]==p["hi"]==1 for p in pairs)
    assert all(p["wins"]==0 for p in pairs if p["metric"]=="mae")
    with pytest.raises(ValueError):pair(rows+rows[:1],[("a","b")])
    assert set(STRATA["primary96"]).isdisjoint(STRATA["new304"])


def test_timing():
    import numpy as np
    from cognitive_ultrasound.rb_confirm import clocks
    a=clocks(np.array([12.,8.,.5,.5]),4,False)
    assert a==clocks(np.array([8.,.5,.5]),4,True)
    assert a["steady_ms"]==500 and a["warm_s"]==9
