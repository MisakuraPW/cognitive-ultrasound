import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location("uniform",Path(__file__).parents[1]/"scripts/rb_protocol.py")
u=importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)


def test_missing_and_incomplete():
    rows=[dict(case=i,frames=176+(i<167),mask="0"*64,lines=14,projection=0,
               **dict.fromkeys(u.Q,.34)) for i in range(500)]
    assert u.check(rows)["all_ssim"]==pytest.approx(.34)
    for key,value in [("frames",64),("lines",13),("case",1),("projection",.01),("all_ssim","nan")]:
        with pytest.raises(ValueError):u.check([dict(rows[0],**{key:value}),*rows[1:]])


def test_clocks():
    rows=[dict(mode="now",metric=k,n=(87167 if k in u.T[2:5] else 500),fps=88167/500,
        mean=2 if k=="steady_ms" else 1,p50=1,p95=1,p99=1,maximum=2) for k in u.T]
    assert u.timing(rows,[],"now",False,None)["steady_ms"]==2
    with pytest.raises(ValueError):u.timing(rows[1:],[],"now",False,None)
    with pytest.raises(ValueError):u.timing([dict(rows[0],n=501),*rows[1:]],[],"now",False,None)
    with pytest.raises(ValueError):u.timing([dict(r,mean=1) for r in rows],[],"now",False,None)
